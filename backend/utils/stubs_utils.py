import os
import pickle
from typing import Any, Optional


def save_stub(stub_path: Optional[str], obj: Any) -> None:
    """
    Save a Python object to a file using pickle, creating directories if needed.

    Args:
        stub_path (str): Path to save the pickle file.
        obj (Any): Python object to serialize.
    """
    if stub_path is None:
        raise ValueError("stub_path cannot be None")

    os.makedirs(os.path.dirname(stub_path), exist_ok=True)

    with open(stub_path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def read_stub(read_from_stub: bool, stub_path: Optional[str]) -> Optional[Any]:
    """
    Read a Python object from a pickle file if it exists and reading is enabled.

    Args:
        read_from_stub (bool): Whether to attempt reading from the stub.
        stub_path (str | None): Path to the pickle file.

    Returns:
        The unpickled Python object, or None if conditions are not met.
    """
    if read_from_stub and stub_path and os.path.exists(stub_path):
        with open(stub_path, 'rb') as f:
            return pickle.load(f)
    return None
