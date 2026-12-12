"""Retrieve a saved checkpoint from its original private Kaggle run."""

import io
import json
import struct
from time import perf_counter

import requests
import torch


RANGE_BLOCK = 32 * 1024**2
TENSOR_BLOCK = 8 * 1024**2
DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}


def archive_url(kernel, filename="ruroberta-best.zip"):
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiListKernelSessionOutputRequest

    owner, slug, version = api.parse_kernel_string(kernel)
    request = ApiListKernelSessionOutputRequest()
    request.user_name = owner
    request.kernel_slug = slug
    if version:
        request.version_label = api._kernel_version_label(version)
    with api.build_kaggle_client() as client:
        result = client.kernels.kernels_api_client.list_kernel_session_output(request)
    for file in result.files or []:
        if file.file_name == filename:
            return file.url
    raise FileNotFoundError(f"The run did not export {filename}")


class RemoteArchive(io.RawIOBase):
    def __init__(self, session, url, block=RANGE_BLOCK):
        self.session = session
        self.url = url
        self.block = block
        self.position = 0
        self.cache_start = -1
        self.cached = b""
        _, self.size = self.fetch(0, 0)

    def fetch(self, start, end):
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
        for attempt in range(3):
            try:
                with self.session.get(self.url, headers=headers, stream=True, timeout=(15, 50)) as response:
                    if response.status_code != 206:
                        raise OSError(f"Kaggle artifact requires byte ranges, HTTP {response.status_code}")
                    range_header = response.headers.get("Content-Range", "")
                    content = response.content
                if range_header.startswith(f"bytes {start}-{end}/") and len(content) == end-start+1:
                    return content, int(range_header.rsplit("/", 1)[1])
                raise OSError("Received an incomplete artifact range")
            except requests.RequestException:
                if attempt == 2:
                    raise OSError("Couldn't read the Kaggle artifact after three attempts") from None

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        reference = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = reference[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before the archive")
        self.position = position
        return position

    def read(self, size=-1):
        limit = self.size if size < 0 else min(self.position+size, self.size)
        chunks = []
        while self.position < limit:
            start = (self.position//self.block)*self.block
            if self.cache_start != start:
                self.cached, _ = self.fetch(start, min(start+self.block, self.size)-1)
                self.cache_start = start
            consumed = min(limit-self.position, len(self.cached)-(self.position-start))
            offset = self.position-start
            chunks.append(self.cached[offset:offset+consumed])
            self.position += consumed
        return b"".join(chunks)


def load_weights(stream, model):
    length = struct.unpack("<Q", stream.read(8))[0]
    if not 0 < length < 16 * 1024**2:
        raise ValueError("Invalid safetensors header size")
    header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    destination = model.state_dict()
    if set(header) != set(destination):
        raise ValueError("Checkpoint parameter names differ from the loaded RuRoBERTa architecture")
    byte_position = 0
    started = perf_counter()
    next_report = 256 * 1024**2
    with torch.no_grad():
        for name, metadata in sorted(header.items(), key=lambda entry: entry[1]["data_offsets"][0]):
            start, end = metadata["data_offsets"]
            parameter = destination[name]
            dtype = DTYPES[metadata["dtype"]]
            element_size = torch.empty((), dtype=dtype).element_size()
            if start != byte_position or list(parameter.shape) != metadata["shape"] or parameter.numel()*element_size != end-start:
                raise ValueError(f"Invalid tensor layout for {name}")
            target = parameter.view(-1)
            for offset in range(0, end-start, TENSOR_BLOCK):
                size = min(TENSOR_BLOCK, end-start-offset)
                content = bytearray(stream.read(size))
                if len(content) != size:
                    raise OSError(f"Incomplete tensor data for {name}")
                begin = offset//element_size
                target[begin:begin+size//element_size].copy_(torch.frombuffer(content, dtype=dtype))
                byte_position += size
                if byte_position >= next_report:
                    print(f"Loaded {byte_position//1024**2:,} MiB in {perf_counter()-started:.1f}s", flush=True)
                    next_report += 256 * 1024**2
    if stream.read(1):
        raise ValueError("Unexpected payload at the end of checkpoint")
