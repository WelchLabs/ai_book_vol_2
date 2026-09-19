import sys

class _TorchNotInBrowser:
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError(
                "PyTorch isn't available in the browser (JupyterLite); "
                "run this notebook locally instead."
            )
        return None

sys.meta_path.insert(0, _TorchNotInBrowser())
