from dataclasses import dataclass


@dataclass(frozen=True)
class MethodSpec:
    name: str = "cgf_mq_native"
    label: str = "CompKV"
    sparse: bool = True


def get_method(name):
    if name != "cgf_mq_native":
        raise ValueError("only cgf_mq_native is included")
    return MethodSpec()
