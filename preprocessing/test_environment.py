import importlib
import pkgutil

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "tensorflow",
    "wfdb",
]


def check_package(name):
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        print(f"{name}: installed, version {version}")
        return module
    except ModuleNotFoundError:
        print(f"ERROR: Package '{name}' is not installed. Please install it manually.")
        return None
    except Exception as exc:
        print(f"ERROR: Failed to import '{name}': {exc}")
        return None


def main():
    all_installed = True
    modules = {}

    for package in REQUIRED_PACKAGES:
        module = check_package(package)
        if module is None:
            all_installed = False
        else:
            modules[package] = module

    if "tensorflow" in modules:
        try:
            tf = modules["tensorflow"]
            devices = tf.config.list_physical_devices()
            device_names = [device.name for device in devices]
            print("TensorFlow available devices:", device_names or ["None detected"])
        except Exception as exc:
            print(f"ERROR: Unable to query TensorFlow devices: {exc}")
            all_installed = False

    print()
    if all_installed:
        print("Environment setup successful!")
    else:
        print("Environment setup incomplete. Please install the missing packages and retry.")


if __name__ == "__main__":
    main()
