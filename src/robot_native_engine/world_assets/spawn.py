"""Backend-specific world spawning hook."""
def spawn(backend, asset, pose):
    return backend.spawn(asset, pose)
