from __future__ import annotations
from dataclasses import dataclass
import errno
from fcntl import F_GETFL, F_SETFL, fcntl, ioctl
import mmap
import os
from select import select
from typing import Callable, Iterator

from .device import Device
from .v4l2 import *


@dataclass(frozen=True)
class StreamFrameMetadata:
    """
    Metadata copied from a dequeued V4L2 buffer.
    """

    buffer_index: int
    bytesused: int
    flags: int
    field: int
    sequence: int
    timestamp_sec: int
    timestamp_usec: int

    @property
    def timestamp_us(self) -> int:
        return self.timestamp_sec * 1_000_000 + self.timestamp_usec

    @property
    def timestamp_type(self) -> int:
        return self.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK

    @property
    def timestamp_source(self) -> int:
        return self.flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK

    @property
    def has_error(self) -> bool:
        return bool(self.flags & V4L2_BUF_FLAG_ERROR)


@dataclass(frozen=True)
class StreamFrame:
    """
    Captured frame bytes and their V4L2 buffer metadata.
    """

    data: bytes
    metadata: StreamFrameMetadata

    def __bytes__(self) -> bytes:
        return self.data

    def __len__(self) -> int:
        return len(self.data)


class Stream:
    """
    Class that uses Device for capturing frames.
    When iterating over Stream object, it returns newly captured frame every iteration
    """

    def __init__(self, device: Device) -> None:
        """
        Parameters
        ----------
        device : Device
            Device that should be used for streaming

        Raises
        ------
        IOError
            If there is not enough memory for a buffer
        """

        self._context_level = 0
        self.device = device

        self._open()

    def __iter__(self) -> Iterator[bytes]:
        """
        Yields the captured frame every iteration
        """

        for frame in self.iter_frames():
            yield frame.data

    def iter_frames(
        self,
        stop_requested: Callable[[], bool] | None = None,
        select_timeout: float | None = None,
    ) -> Iterator[StreamFrame]:
        """
        Yields captured frames with V4L2 buffer metadata.
        """

        if self.f_cam.closed:
            self._open()

        if stop_requested is not None and select_timeout is None:
            select_timeout = 0.25

        ioctl(self.f_cam, VIDIOC_STREAMON,
              ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE))

        try:
            while True:
                if stop_requested is not None and stop_requested():
                    break

                ready, _, _ = select((self.f_cam, ), (), (), select_timeout)
                if not ready:
                    continue
                if stop_requested is not None and stop_requested():
                    break

                buf = self.buffers[0][0]
                try:
                    ioctl(self.f_cam, VIDIOC_DQBUF, buf)
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    raise

                metadata = StreamFrameMetadata(
                    buffer_index=int(buf.index),
                    bytesused=int(buf.bytesused),
                    flags=int(buf.flags),
                    field=int(buf.field),
                    sequence=int(buf.sequence),
                    timestamp_sec=int(buf.timestamp.tv_sec),
                    timestamp_usec=int(buf.timestamp.tv_usec),
                )
                frame = StreamFrame(
                    data=bytes(self.buffers[buf.index][1][:buf.bytesused]),
                    metadata=metadata,
                )
                ioctl(self.f_cam, VIDIOC_QBUF, buf)

                yield frame
        finally:
            self._stop()

    def _open(self):
        self.f_cam = open(self.device.path, "rb+", buffering=0)
        flags = fcntl(self.f_cam.fileno(), F_GETFL)
        fcntl(self.f_cam.fileno(), F_SETFL, flags | os.O_NONBLOCK)

        req = v4l2_requestbuffers()
        req.count = 4
        req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE
        req.memory = V4L2_MEMORY_MMAP
        ioctl(self.f_cam, VIDIOC_REQBUFS, req)

        if req.count == 0:
            raise IOError("Not enough buffer memory")

        self.buffers = []
        for i in range(req.count):
            buf = v4l2_buffer()
            buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE
            buf.memory = V4L2_MEMORY_MMAP
            buf.index = i
            ioctl(self.f_cam, VIDIOC_QUERYBUF, buf)

            buffer = mmap.mmap(self.f_cam.fileno(),
                               length=buf.length,
                               flags=mmap.MAP_SHARED,
                               prot=mmap.PROT_READ,
                               offset=buf.m.offset)
            ioctl(self.f_cam, VIDIOC_QBUF, buf)

            self.buffers.append((buf, buffer))

    def _stop(self) -> None:
        ioctl(self.f_cam, VIDIOC_STREAMOFF,
              ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE))
        for buffer in self.buffers:
            buffer[1].close()
        self.f_cam.close()
