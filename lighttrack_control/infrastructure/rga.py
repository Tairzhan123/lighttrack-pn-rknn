"""Stable project C ABI; Rockchip structures stay inside the compiled bridge."""
import ctypes as C
from pathlib import Path
import time

import numpy as np

FORMATS = {'BGR':0, 'RGB':1, 'UYVY':2, 'YUYV':3, 'NV12':4}
COLOR_SPACES = {'bt601_limited':1, 'bt601_full':2, 'bt709_limited':3}


class FrameInfo(C.Structure):
    _fields_ = [('driver_timestamp',C.c_double), ('dequeued_monotonic',C.c_double),
                ('sequence',C.c_uint32), ('flags',C.c_uint32),
                ('input_dma',C.c_uint32), ('drained_frames',C.c_uint32)]


def padded_rgb(image):
    """Give all RGA cores a 16-pixel stride, preserving visible coordinates."""
    image=np.asarray(image)
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('RGA expects an HxWx3 uint8 image')
    h,w=image.shape[:2]
    if min(h,w)<2:
        raise ValueError('RGA requires image dimensions of at least 2 pixels')
    stride=(w+15)//16*16
    if stride==w and image.flags.c_contiguous:
        return image,stride
    storage=np.empty((h,stride,3),dtype=np.uint8)
    storage[:,:w]=image
    storage[:,w:]=image[:,-1:]
    return storage,stride


class RgaEngine:
    def __init__(self, library, color_space='bt601_limited'):
        self.path=str(Path(library).resolve())
        self.color_space=COLOR_SPACES[color_space]
        try:
            self.lib=C.CDLL(self.path)
        except OSError as exc:
            raise OSError(f'Cannot load RGA bridge {self.path}. Build it on the board with '
                          f'python3 tools/build_rga.py. {exc}') from exc
        signatures={
            'lt_rga_abi_version':([],C.c_int),
            'lt_frame_info_size':([],C.c_size_t),
            'lt_rga_error':([],C.c_char_p), 'lt_rga_info':([],C.c_char_p),
            'lt_rga_transform':([C.c_void_p,C.c_size_t]+[C.c_int]*4+
                                [C.c_void_p,C.c_size_t]+[C.c_int]*5,C.c_int),
            'lt_camera_open':([C.c_char_p]+[C.c_int]*8,C.c_void_p),
            'lt_camera_read':([C.c_void_p,C.c_void_p,C.c_size_t,C.c_int,C.c_int,
                               C.POINTER(FrameInfo)],C.c_int),
            'lt_camera_fps':([C.c_void_p],C.c_double),
            'lt_camera_fps_accepted':([C.c_void_p],C.c_int),
            'lt_camera_close':([C.c_void_p],None),
        }
        try:
            for name,(arguments,result) in signatures.items():
                fn=getattr(self.lib,name)
                fn.argtypes,fn.restype=arguments,result
        except AttributeError as exc:
            raise OSError('Incompatible RGA bridge; rebuild tools/build_rga.py on the board') from exc
        if self.lib.lt_rga_abi_version()!=1 or self.lib.lt_frame_info_size()!=C.sizeof(FrameInfo):
            raise OSError('RGA bridge ABI mismatch; rebuild tools/build_rga.py on this board')

    def error(self):
        return (self.lib.lt_rga_error() or b'Unknown RGA error').decode(errors='replace')

    def info(self):
        return (self.lib.lt_rga_info() or b'RGA information unavailable').decode(errors='replace')

    def transform(self, image, size, source_format='BGR', dest_format='BGR'):
        source,ss=padded_rgb(image)
        h,w=image.shape[:2]
        dw,dh=map(int,size)
        if min(dw,dh)<2:
            raise ValueError('RGA destination dimensions must be at least 2')
        ds=(dw+15)//16*16
        if dest_format=='NV12':
            if dw%2 or dh%2:
                raise ValueError('NV12 requires even dimensions')
            dest=np.empty((dh*3//2,ds),dtype=np.uint8)
        else:
            dest=np.empty((dh,ds,3),dtype=np.uint8)
        result=self.lib.lt_rga_transform(source.ctypes.data,source.nbytes,w,h,ss,FORMATS[source_format],
                                          dest.ctypes.data,dest.nbytes,dw,dh,ds,FORMATS[dest_format],
                                          1 if dest_format=='NV12' else self.color_space)
        if result!=0:
            raise RuntimeError(self.error())
        # Stripping stride padding is a copy for odd-width tracker patches.
        return np.ascontiguousarray(dest[:,:dw])


class RgaCapture:
    """V4L2 acquisition with synchronous RGA preprocessing into owned arrays."""
    def __init__(self, camera, video, engine):
        self.engine,self.camera,self.video=engine,camera,video
        device_path = f'/dev/video{camera.device}' if isinstance(camera.device, int) else str(camera.device)
        self.handle=engine.lib.lt_camera_open(device_path.encode(),
            camera.width,camera.height,video.width,video.height,camera.fps,
            FORMATS[camera.pixel_format],camera.buffer_count,engine.color_space)
        if not self.handle:
            raise OSError(engine.error())
        self.actual_fps=engine.lib.lt_camera_fps(self.handle)
        self.fps_accepted=bool(engine.lib.lt_camera_fps_accepted(self.handle))

    def read(self):
        if not self.handle:
            raise RuntimeError('RGA capture is closed')
        h,w=self.video.height,self.video.width
        stride=(w+15)//16*16
        storage=np.empty((h,stride,3),dtype=np.uint8)
        info=FrameInfo()
        started=time.monotonic()
        ret=self.engine.lib.lt_camera_read(self.handle,storage.ctypes.data,storage.nbytes,stride,
                                           self.camera.read_timeout_ms,C.byref(info))
        finished=time.monotonic()
        if ret==0:
            raise TimeoutError(f'No V4L2 frame within {self.camera.read_timeout_ms} ms')
        if ret<0:
            raise RuntimeError(self.engine.error())
        # Each read allocates independent storage. The driver can requeue its
        # DMA buffer without changing arrays already in tracking/streaming.
        frame=np.ascontiguousarray(storage[:,:w])
        flags=info.flags
        metadata=dict(capture_backend='v4l2_rga',driver_sequence=int(info.sequence),
            driver_timestamp=float(info.driver_timestamp),driver_buffer_flags=int(flags),
            driver_timestamp_monotonic=(flags & 0xE000)==0x2000,
            driver_timestamp_source={0:'eof',0x10000:'soe'}.get(flags & 0x70000,'unknown'),
            frame_dequeued_monotonic=info.dequeued_monotonic,
            frame_processing_finished_monotonic=finished,
            rga_preprocess_ms=1000.*(finished-info.dequeued_monotonic),
            camera_read_ms=1000.*(finished-started),
            capture_memory='dmabuf' if info.input_dma else 'mmap_virtual',
            drained_capture_frames=int(info.drained_frames))
        return frame,metadata

    def release(self):
        if self.handle:
            self.engine.lib.lt_camera_close(self.handle)
            self.handle=None
