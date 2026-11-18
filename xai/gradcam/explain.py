"""Grad-CAM-specific entry point; shared image handling lives in xai.common."""


def main():
    from ..cli import main as explain
    explain(default_method='gradcam')


if __name__ == '__main__':
    main()
