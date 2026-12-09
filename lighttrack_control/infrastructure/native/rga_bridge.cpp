// Project-owned C ABI around the board's installed Rockchip IM2D headers.
// Build with tools/build_rga.py on the board; do not copy an x86 .so to ARM.
#include <cstddef>
#include <cstdio>
#include <im2d.h>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <poll.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <cerrno>
#include <cstdint>
#include <climits>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error_text;
std::mutex rga_mutex; // Serialize driver calls, never camera polling.
int xioctl(int fd, unsigned long request, void *argument) {
    int ret;
    do { ret = ioctl(fd, request, argument); } while (ret < 0 && errno == EINTR);
    return ret;
}
void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}
void syscall_ok(int ret, const char *operation) {
    if (ret < 0) throw std::runtime_error(std::string(operation)+": "+strerror(errno));
}
double monotonic_now() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec/1e9;
}
int pixel_format(int id) {
    switch (id) {
    case 0: return RK_FORMAT_BGR_888;
    case 1: return RK_FORMAT_RGB_888;
    case 2: return RK_FORMAT_UYVY_422;
    case 3: return RK_FORMAT_YUYV_422;
    case 4: return RK_FORMAT_YCbCr_420_SP;
    default: throw std::runtime_error("Unsupported project RGA format ID");
    }
}
size_t buffer_bytes(int w, int h, int stride, int format) {
    require(w >= 2 && h >= 2 && w <= 16384 && h <= 16384 && stride >= w && stride <= 32768,
            "Invalid RGA dimensions/stride");
    if (format == 4) {
        require(w%2 == 0 && h%2 == 0 && stride%2 == 0, "NV12 requires even dimensions");
        return size_t(stride)*h*3/2;
    }
    if (format == 2 || format == 3) {
        require(w%2 == 0 && h%2 == 0 && stride%2 == 0, "Packed YUV requires even dimensions");
        return size_t(stride)*h*2;
    }
    require(format == 0 || format == 1, "Unsupported RGA memory format");
    return size_t(stride)*h*3;
}
void rga_ok(IM_STATUS status, const char *operation) {
    if (status != IM_STATUS_SUCCESS && status != IM_STATUS_NOERROR)
        throw std::runtime_error(std::string(operation)+": "+imStrError(status));
}
int csc_mode(int choice, bool to_yuv) {
    if (to_yuv) return choice == 3 ? IM_RGB_TO_YUV_BT709_LIMIT : IM_RGB_TO_YUV_BT601_LIMIT;
    if (choice == 1) return IM_YUV_TO_RGB_BT601_LIMIT;
    if (choice == 2) return IM_YUV_TO_RGB_BT601_FULL;
    if (choice == 3) return IM_YUV_TO_RGB_BT709_LIMIT;
    throw std::runtime_error("Invalid color-space selection");
}
struct ImportedVirtualBuffer {
    rga_buffer_handle_t handle = 0;
    ImportedVirtualBuffer(void *memory, size_t bytes, bool enabled) {
        if (!enabled) return;
        require(bytes<=INT_MAX,"RGA destination allocation is too large to import");
        std::lock_guard<std::mutex> lock(rga_mutex);
        handle=importbuffer_virtualaddr(memory,int(bytes));
        require(handle!=0,"RGA could not import camera destination buffer");
    }
    ImportedVirtualBuffer(const ImportedVirtualBuffer &) = delete;
    ImportedVirtualBuffer &operator=(const ImportedVirtualBuffer &) = delete;
    ~ImportedVirtualBuffer() {
        if (handle) {
            std::lock_guard<std::mutex> lock(rga_mutex);
            releasebuffer_handle(handle);
        }
    }
};
void transform(rga_buffer_t src, rga_buffer_t dst, int color_space) {
    std::lock_guard<std::mutex> lock(rga_mutex);
    rga_ok(imcheck(src,dst,{},{}), "RGA imcheck");
    if (src.format == dst.format) {
        rga_ok(imresize(src,dst,0.,0.,IM_INTERP_LINEAR,1), "RGA resize");
    } else if (src.width == dst.width && src.height == dst.height) {
        int mode = IM_COLOR_SPACE_DEFAULT;
        if (src.format == RK_FORMAT_UYVY_422 || src.format == RK_FORMAT_YUYV_422 ||
            src.format == RK_FORMAT_YCbCr_420_SP)
            mode = csc_mode(color_space,false);
        else if (dst.format == RK_FORMAT_YCbCr_420_SP)
            mode = csc_mode(color_space,true);
        rga_ok(imcvtcolor(src,dst,src.format,dst.format,mode,1), "RGA color conversion");
    } else {
        // Compound camera conversion + resize; compatible with RGA2 (RK3576) and RGA3 (RK3588).
        src.color_space_mode = csc_mode(color_space,false);
        rga_ok(improcess(src,dst,{}, {},{}, {},IM_SYNC), "RGA conversion/resize");
    }
}
struct Buffer {
    void *mapping = nullptr;
    size_t length = 0;
    int dma_fd = -1;
    rga_buffer_handle_t handle = 0;
};
struct Camera {
    int fd = -1;
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    bool streaming = false;
    int width=0, height=0, stride=0, format=2, out_w=0, out_h=0, color_space=1;
    double actual_fps = 0.;
    bool fps_accepted = false;
    std::vector<Buffer> buffers;
    ~Camera() {
        if (streaming) xioctl(fd,VIDIOC_STREAMOFF,&type);
        for (auto &buffer: buffers) {
            if (buffer.handle) {
                std::lock_guard<std::mutex> lock(rga_mutex);
                releasebuffer_handle(buffer.handle);
            }
            if (buffer.mapping) munmap(buffer.mapping,buffer.length);
            if (buffer.dma_fd >= 0) close(buffer.dma_fd);
        }
        if (fd >= 0) close(fd);
    }
    void prepare(v4l2_buffer &buffer, v4l2_plane &plane, unsigned index=0) {
        buffer={}; plane={};
        buffer.type=type; buffer.memory=V4L2_MEMORY_MMAP; buffer.index=index;
        if (type == V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
            buffer.length=1; buffer.m.planes=&plane;
        }
    }
    void queue(unsigned index) {
        v4l2_buffer b{}; v4l2_plane p{}; prepare(b,p,index);
        syscall_ok(xioctl(fd,VIDIOC_QBUF,&b),"VIDIOC_QBUF");
    }
};
}

extern "C" {
struct lt_frame_info {
    double driver_timestamp;
    double dequeued_monotonic;
    uint32_t sequence;
    uint32_t flags;
    uint32_t input_dma;
    uint32_t drained_frames;
};
int lt_rga_abi_version() { return 1; }
size_t lt_frame_info_size() { return sizeof(lt_frame_info); }
const char *lt_rga_error() { return error_text.c_str(); }
const char *lt_rga_info() { return querystring(RGA_ALL); }

int lt_rga_transform(void *source, size_t source_size, int sw, int sh, int ss, int sf,
                     void *dest, size_t dest_size, int dw, int dh, int ds, int df, int csc) {
    try {
        require(source && dest,"Null RGA buffer");
        require(source_size >= buffer_bytes(sw,sh,ss,sf),"RGA source buffer too small");
        require(dest_size >= buffer_bytes(dw,dh,ds,df),"RGA destination buffer too small");
        auto src=wrapbuffer_virtualaddr(source,sw,sh,pixel_format(sf),ss,sh);
        auto dst=wrapbuffer_virtualaddr(dest,dw,dh,pixel_format(df),ds,dh);
        transform(src,dst,csc);
        return 0;
    } catch (const std::exception &e) { error_text=e.what(); return -1; }
}

void *lt_camera_open(const char *device, int width, int height, int out_w, int out_h,
                     int fps, int format, int buffer_count, int color_space) {
    try {
        require(device && fps>0 && buffer_count>=2 && buffer_count<=16,
                "Invalid camera arguments");
        require(format==2 || format==3 || format==4,
                "RGA capture supports UYVY, YUYV, or NV12 (RGA2/v4l2loopback)");
        buffer_bytes(width,height,width,format);
        buffer_bytes(out_w,out_h,out_w,0);
        auto camera=std::make_unique<Camera>();
        camera->fd=open(device,O_RDWR|O_NONBLOCK|O_CLOEXEC);
        syscall_ok(camera->fd,"Open V4L2 camera");
        v4l2_capability cap{};
        syscall_ok(xioctl(camera->fd,VIDIOC_QUERYCAP,&cap),"VIDIOC_QUERYCAP");
        uint32_t caps=(cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
        require(caps & V4L2_CAP_STREAMING,"Camera does not support streaming buffers");
        if (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE) camera->type=V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
        else require(caps & V4L2_CAP_VIDEO_CAPTURE,"Device is not a capture camera");
        v4l2_format fmt{}; fmt.type=camera->type;
        uint32_t fourcc = format==2 ? V4L2_PIX_FMT_UYVY
                        : format==3 ? V4L2_PIX_FMT_YUYV
                                    : V4L2_PIX_FMT_NV12;
        if (camera->type==V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
            fmt.fmt.pix_mp.width=width; fmt.fmt.pix_mp.height=height;
            fmt.fmt.pix_mp.pixelformat=fourcc; fmt.fmt.pix_mp.field=V4L2_FIELD_NONE;
            fmt.fmt.pix_mp.num_planes=1;
        } else {
            fmt.fmt.pix.width=width; fmt.fmt.pix.height=height;
            fmt.fmt.pix.pixelformat=fourcc; fmt.fmt.pix.field=V4L2_FIELD_NONE;
        }
        syscall_ok(xioctl(camera->fd,VIDIOC_S_FMT,&fmt),"VIDIOC_S_FMT");
        uint32_t actual_w,actual_h,actual_format,line_bytes;
        if (camera->type==V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) {
            require(fmt.fmt.pix_mp.num_planes==1,"Only one memory plane is supported");
            actual_w=fmt.fmt.pix_mp.width; actual_h=fmt.fmt.pix_mp.height;
            actual_format=fmt.fmt.pix_mp.pixelformat; line_bytes=fmt.fmt.pix_mp.plane_fmt[0].bytesperline;
        } else {
            actual_w=fmt.fmt.pix.width; actual_h=fmt.fmt.pix.height;
            actual_format=fmt.fmt.pix.pixelformat; line_bytes=fmt.fmt.pix.bytesperline;
        }
        require(actual_w==unsigned(width) && actual_h==unsigned(height) && actual_format==fourcc,
                "Camera changed requested resolution/format; adjust config explicitly");
        const int bpp = format==4 ? 1 : 2;
        require(line_bytes>=unsigned(width*bpp) && line_bytes%unsigned(bpp)==0,
                "Invalid capture line stride");
        const int pixel_stride = int(line_bytes / unsigned(bpp));
        const size_t min_frame_bytes = buffer_bytes(width,height,pixel_stride,format);
        camera->width=width; camera->height=height; camera->stride=pixel_stride;
        camera->format=format; camera->out_w=out_w; camera->out_h=out_h; camera->color_space=color_space;
        v4l2_streamparm rate{}; rate.type=camera->type;
        rate.parm.capture.timeperframe.numerator=1; rate.parm.capture.timeperframe.denominator=fps;
        camera->fps_accepted=xioctl(camera->fd,VIDIOC_S_PARM,&rate)==0;
        if (camera->fps_accepted && rate.parm.capture.timeperframe.numerator)
            camera->actual_fps=double(rate.parm.capture.timeperframe.denominator)/rate.parm.capture.timeperframe.numerator;
        v4l2_requestbuffers req{}; req.count=buffer_count; req.type=camera->type; req.memory=V4L2_MEMORY_MMAP;
        syscall_ok(xioctl(camera->fd,VIDIOC_REQBUFS,&req),"VIDIOC_REQBUFS");
        require(req.count>=2 && req.count<=32,"Invalid capture buffer count");
        camera->buffers.resize(req.count);
        for (unsigned i=0;i<req.count;++i) {
            v4l2_buffer b{}; v4l2_plane p{}; camera->prepare(b,p,i);
            syscall_ok(xioctl(camera->fd,VIDIOC_QUERYBUF,&b),"VIDIOC_QUERYBUF");
            auto &buffer=camera->buffers[i];
            buffer.length=camera->type==V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE ? p.length : b.length;
            require(buffer.length>=min_frame_bytes,"Capture allocation is too small");
            v4l2_exportbuffer exp{}; exp.type=camera->type; exp.index=i; exp.plane=0; exp.flags=O_CLOEXEC;
            if (xioctl(camera->fd,VIDIOC_EXPBUF,&exp)==0) {
                buffer.dma_fd=exp.fd;
                std::lock_guard<std::mutex> lock(rga_mutex);
                buffer.handle=importbuffer_fd(exp.fd,int(buffer.length));
                require(buffer.handle!=0,"RGA could not import camera DMA buffer");
            } else {
                off_t offset=camera->type==V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE ? p.m.mem_offset : b.m.offset;
                void *mapping=mmap(nullptr,buffer.length,PROT_READ|PROT_WRITE,MAP_SHARED,camera->fd,offset);
                require(mapping!=MAP_FAILED,"Cannot mmap camera buffer");
                buffer.mapping=mapping;
            }
            camera->queue(i);
        }
        syscall_ok(xioctl(camera->fd,VIDIOC_STREAMON,&camera->type),"VIDIOC_STREAMON");
        camera->streaming=true;
        return camera.release();
    } catch (const std::exception &e) { error_text=e.what(); return nullptr; }
}

int lt_camera_read(void *opaque, void *dest, size_t dest_size, int dest_stride,
                    int timeout_ms, lt_frame_info *info) {
    try {
        auto &camera=*static_cast<Camera *>(opaque);
        require(dest && info && timeout_ms>0,"Invalid camera read arguments");
        require(dest_size>=buffer_bytes(camera.out_w,camera.out_h,dest_stride,0),"Camera output too small");
        pollfd wait{camera.fd,POLLIN,0};
        int result;
        do { result=poll(&wait,1,timeout_ms); } while (result<0 && errno==EINTR);
        syscall_ok(result,"Camera poll");
        if (!result) return 0;
        require(!(wait.revents&(POLLERR|POLLHUP|POLLNVAL)),"Camera poll reported device failure");
        v4l2_buffer latest{}; v4l2_plane plane{}; camera.prepare(latest,plane);
        if (xioctl(camera.fd,VIDIOC_DQBUF,&latest)<0) {
            if (errno==EAGAIN) return 0;
            syscall_ok(-1,"VIDIOC_DQBUF");
        }
        unsigned index=latest.index;
        try {
            unsigned drained=0;
            // Bound draining by the pool size. Requeue old frames immediately.
            for (size_t i=1;i<camera.buffers.size();++i) {
                v4l2_buffer next{}; v4l2_plane next_plane{}; camera.prepare(next,next_plane);
                if (xioctl(camera.fd,VIDIOC_DQBUF,&next)<0) {
                    if (errno==EAGAIN) break;
                    syscall_ok(-1,"Drain VIDIOC_DQBUF");
                }
                camera.queue(index);
                latest=next; plane=next_plane; index=latest.index;
                if (camera.type==V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE) latest.m.planes=&plane;
                ++drained;
            }
            require(index<camera.buffers.size(),"Driver returned invalid buffer index");
            require(!(latest.flags & V4L2_BUF_FLAG_ERROR),"Driver marked camera frame corrupt");
            size_t used=camera.type==V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE ? plane.bytesused : latest.bytesused;
            require(camera.type!=V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE || plane.data_offset==0,
                    "Nonzero V4L2 plane data offset is unsupported");
            require(used>=buffer_bytes(camera.width,camera.height,camera.stride,camera.format),
                    "Driver returned a short frame");
            auto &buffer=camera.buffers[index];
            info->driver_timestamp=latest.timestamp.tv_sec+latest.timestamp.tv_usec/1e6;
            info->dequeued_monotonic=monotonic_now();
            info->sequence=latest.sequence; info->flags=latest.flags;
            info->input_dma=buffer.handle ? 1 : 0; info->drained_frames=drained;
            rga_buffer_t src=buffer.handle
                ? wrapbuffer_handle(buffer.handle,camera.width,camera.height,pixel_format(camera.format),camera.stride,camera.height)
                : wrapbuffer_virtualaddr(buffer.mapping,camera.width,camera.height,pixel_format(camera.format),camera.stride,camera.height);
            // librga 1.10.x cannot mix imported handles and raw addresses in
            // one job. Import the NumPy destination when the source is an
            // imported DMA-BUF. Keep it alive until synchronous RGA finishes.
            ImportedVirtualBuffer output(dest,buffer_bytes(camera.out_w,camera.out_h,dest_stride,0),
                                         buffer.handle!=0);
            auto dst=output.handle
                ? wrapbuffer_handle(output.handle,camera.out_w,camera.out_h,RK_FORMAT_BGR_888,dest_stride,camera.out_h)
                : wrapbuffer_virtualaddr(dest,camera.out_w,camera.out_h,RK_FORMAT_BGR_888,dest_stride,camera.out_h);
            transform(src,dst,camera.color_space);
        } catch (...) { camera.queue(index); throw; }
        // RGA completed synchronously before the camera can reuse this buffer.
        camera.queue(index);
        return 1;
    } catch (const std::exception &e) { error_text=e.what(); return -1; }
}
double lt_camera_fps(void *opaque) { return static_cast<Camera *>(opaque)->actual_fps; }
int lt_camera_fps_accepted(void *opaque) { return static_cast<Camera *>(opaque)->fps_accepted; }
void lt_camera_close(void *opaque) { delete static_cast<Camera *>(opaque); }
}
