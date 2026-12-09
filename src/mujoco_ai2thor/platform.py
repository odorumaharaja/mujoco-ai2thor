"""Platform markers for compatibility with AI2-THOR scripts."""


class BasePlatform:
    """Base platform marker."""


class CloudRendering(BasePlatform):
    """Headless offscreen rendering (handled via MuJoCo EGL)."""


class Linux64(BasePlatform):
    """Linux64 rendering platform."""


class OSXIntel64(BasePlatform):
    """macOS rendering platform."""
