"""CPU stand-in torch for the vLLM driver tests: no CUDA device (the driver records ``cuda: False``)."""


class cuda:  # noqa: N801 - mirrors torch.cuda
    @staticmethod
    def is_available():
        return False
