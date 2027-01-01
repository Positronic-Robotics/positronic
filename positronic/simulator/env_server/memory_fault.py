"""The end of an Isaac env server whose native code takes a memory fault."""

import signal


def exit_on_memory_fault() -> None:
    """Let a memory fault end the process. Call it after Isaac Lab's ``AppLauncher``, which gives SIGSEGV a Python
    handler.

    Python runs that handler only between two bytecodes, and a native fault repeats its instruction before the next
    one. So under a Python handler the process faults without end.
    """
    signal.signal(signal.SIGSEGV, signal.SIG_DFL)
