"""Metadata fields written by the model-server wrapper."""

HOST = 'host'
PORT = 'port'
# The socket path a server bound instead of a host and a port. One of the two pairs is present, never both.
UDS = 'uds'
LOCAL_STACK = 'local_stack'
MODEL_SERVER_VERSION = 'model_server_version'
SESSION_PARAMS = 'session_params'
EFFECTIVE_PARAMS = 'effective_params'
# The name of each GPU that the server sees, one entry for each device that CUDA exposes,
# or None where the server cannot tell.
GPUS = 'gpus'
