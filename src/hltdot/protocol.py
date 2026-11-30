"""Wire format shared by the client and the API. The client and the API are
deployed apart, so each keeps its own copy of this file: keep them identical.

Every WebSocket frame is zstd(protobuf Envelope) with an XXH64 content
checksum; a frame without one is refused. The schema is built at import time,
so neither side needs protoc:

    message Ping       { uint64 seq = 1; }
    message Pong       { uint64 seq = 1; }
    message Activation { uint32 layer = 1; uint32 tokens = 2; uint32 dim = 3;
                         bytes data = 4;            // mean token state, float32 LE
                         string kind = 5; }         // "emotions" | "persona"
    message Payload    { uint64 seq = 1; uint32 context = 2;
                         string type = 3;           // "prompt" | "sentence"
                         string text = 4; string ts = 5;
                         repeated Activation acts = 6;   // one per kind, each at its own layer
                         uint64 id = 7; }           // the client's entry number: 1, 2, 3...
    message Score      { string name = 1; double value = 2; }
    message Result     { uint64 seq = 1; string type = 2;
                         uint32 window_sentences = 3; uint32 window_tokens = 4;
                         repeated Score emotions = 5;    // highest first
                         repeated Score persona = 6; }   // highest first
    message Error      { uint64 seq = 1; uint32 code = 2; string message = 3; }
    message Envelope   { uint32 version = 1; oneof body { Ping ping = 2; Pong pong = 3;
                         Payload payload = 4; Result result = 5; Error error = 6; } }

Every payload carries one Activation per kind in KINDS, each read at the layer
the session was given for that kind when it was created (POST /sessions). The
same tokens are averaged for both, so they share one token count.

A span travels as its mean and token count. Values are float32 only, the mean
is taken in float64 and rounded once, and NaN/Inf are refused.
"""

import numpy as np
import zstandard
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

VERSION = 4
PACKAGE = "hltdot.v4"
TYPES = ("prompt", "sentence")
KINDS = ("emotions", "persona")       # the kinds of reading a payload is for

_F = descriptor_pb2.FieldDescriptorProto
_SCALAR = {"uint32": _F.TYPE_UINT32, "uint64": _F.TYPE_UINT64, "double": _F.TYPE_DOUBLE,
           "string": _F.TYPE_STRING, "bytes": _F.TYPE_BYTES}

# (message, [(field, number, type, repeated, oneof)])
_SCHEMA = [
    ("Ping", [("seq", 1, "uint64")]),
    ("Pong", [("seq", 1, "uint64")]),
    ("Activation", [("layer", 1, "uint32"), ("tokens", 2, "uint32"), ("dim", 3, "uint32"),
                    ("data", 4, "bytes"), ("kind", 5, "string")]),
    ("Payload", [("seq", 1, "uint64"), ("context", 2, "uint32"), ("type", 3, "string"),
                 ("text", 4, "string"), ("ts", 5, "string"), ("acts", 6, "Activation", True),
                 ("id", 7, "uint64")]),
    ("Score", [("name", 1, "string"), ("value", 2, "double")]),
    ("Result", [("seq", 1, "uint64"), ("type", 2, "string"), ("window_sentences", 3, "uint32"),
                ("window_tokens", 4, "uint32"), ("emotions", 5, "Score", True),
                ("persona", 6, "Score", True)]),
    ("Error", [("seq", 1, "uint64"), ("code", 2, "uint32"), ("message", 3, "string")]),
    ("Envelope", [("version", 1, "uint32"),
                  ("ping", 2, "Ping", False, "body"), ("pong", 3, "Pong", False, "body"),
                  ("payload", 4, "Payload", False, "body"),
                  ("result", 5, "Result", False, "body"),
                  ("error", 6, "Error", False, "body")]),
]


def _build():
    fdp = descriptor_pb2.FileDescriptorProto(name="hltdot_v4.proto", package=PACKAGE,
                                             syntax="proto3")
    for msg_name, fields in _SCHEMA:
        msg = fdp.message_type.add(name=msg_name)
        oneofs = {}
        for name, number, ftype, *rest in fields:
            f = msg.field.add(name=name, number=number)
            f.label = _F.LABEL_REPEATED if rest and rest[0] else _F.LABEL_OPTIONAL
            if ftype in _SCALAR:
                f.type = _SCALAR[ftype]
            else:
                f.type, f.type_name = _F.TYPE_MESSAGE, f".{PACKAGE}.{ftype}"
            if len(rest) > 1:
                if rest[1] not in oneofs:
                    oneofs[rest[1]] = len(msg.oneof_decl)
                    msg.oneof_decl.add(name=rest[1])
                f.oneof_index = oneofs[rest[1]]
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return {name: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"{PACKAGE}.{name}"))
            for name, _ in _SCHEMA}


_MESSAGES = _build()
Score = _MESSAGES["Score"]


def encode(body_name, **fields):
    """One message in an Envelope -> zstd-compressed, checksummed frame."""
    env = _MESSAGES["Envelope"](version=VERSION)
    getattr(env, body_name).CopyFrom(_MESSAGES[body_name.capitalize()](**fields))
    return zstandard.ZstdCompressor(write_checksum=True).compress(env.SerializeToString())


def decode(frame):
    """Frame -> (body_name, message). ValueError on anything malformed."""
    try:
        if not zstandard.get_frame_parameters(frame).has_checksum:
            raise ValueError("frame has no content checksum")
        env = _MESSAGES["Envelope"].FromString(zstandard.ZstdDecompressor().decompress(frame))
    except Exception as e:                          # zstd and protobuf raise unrelated types
        raise ValueError(f"undecodable frame: {e}") from e
    if env.version != VERSION:
        raise ValueError(f"protocol version {env.version}, expected {VERSION}")
    body = env.WhichOneof("body")
    if body is None:
        raise ValueError("empty envelope")
    return body, getattr(env, body)


def pack_activation(states, layer, kind):
    """[tokens, dim] float32 token states of one span at `layer` -> Activation of
    their mean, tagged with its kind (KINDS)."""
    if kind not in KINDS:
        raise ValueError(f"kind '{kind}' is not one of {KINDS}")
    s = np.asarray(states)
    if s.ndim != 2 or s.shape[0] == 0:
        raise ValueError(f"expected a non-empty [tokens, dim] array, got {s.shape}")
    if s.dtype != np.float32 or not np.isfinite(s).all():
        raise ValueError("token states must be finite float32")
    mean = s.astype(np.float64).mean(axis=0).astype("<f4")
    return _MESSAGES["Activation"](layer=layer, tokens=s.shape[0], dim=mean.shape[0],
                                   data=mean.tobytes(), kind=kind)


def unpack_activation(act):
    """Activation -> (mean float32 [dim], tokens), every size and value checked."""
    if act.tokens == 0 or act.dim == 0 or len(act.data) != act.dim * 4:
        raise ValueError(f"activation of {act.tokens} tokens, dim {act.dim}, "
                         f"{len(act.data)} bytes is malformed")
    mean = np.frombuffer(act.data, dtype="<f4")
    if not np.isfinite(mean).all():
        raise ValueError("activation contains NaN or Inf")
    return mean, act.tokens
