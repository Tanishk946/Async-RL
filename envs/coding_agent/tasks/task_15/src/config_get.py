def get_port(config: dict[str, int]) -> int:
    """Return the service port from config, defaulting to 8080."""
    # BUG: wrong key name
    return config.get('ports', 8080)
