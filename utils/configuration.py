def load_yaml(path):
    """Load a YAML file and return the data as a Python object."""
    import yaml
    with open(path, "r") as file:
        return yaml.load(file, yaml.SafeLoader)