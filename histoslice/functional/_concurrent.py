"""Shared multiprocessing settings."""

# Always use "spawn": libvips/pyvips is multithreaded, so forking can hang
# workers. Being explicit also keeps behaviour identical across platforms and
# Python versions (the default changes to "forkserver" on Linux in 3.14).
DEFAULT_START_METHOD = "spawn"
