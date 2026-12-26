"""Windows local video memory charged to this process (DXGI adapter 0)."""

import ctypes as c, uuid


def monitor():
    ptr = c.c_void_p

    def guid(s):
        return (c.c_byte * 16).from_buffer_copy(uuid.UUID(s).bytes_le)

    def call(obj, slot, *args):
        table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
        hr = c.WINFUNCTYPE(c.c_long, ptr, *([c.c_void_p] * len(args)))(table[slot])(
            obj, *args
        )
        if hr < 0:
            raise OSError(hr)

    f = ptr()
    a = ptr()
    b = ptr()
    hr = c.windll.dxgi.CreateDXGIFactory1(
        guid("770aae78-f26f-4dba-a829-253c83d1b387"), c.byref(f)
    )
    if hr < 0:
        raise OSError(hr)
    call(f, 12, 0, c.byref(a))
    call(a, 0, guid("645967A4-1392-4310-A798-8053CE3E93FD"), c.byref(b))

    def usage():
        info = (c.c_uint64 * 4)()
        call(b, 14, 0, 0, info)
        return info[1]

    return usage
