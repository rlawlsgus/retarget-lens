"""Entry file of the default rule file motion_labeler.yaml: RetLens calls label(human, context) for each motion.
The labeler itself is retlens.motion_labeler (part of RetLens, so it runs in the installed program too)."""

from retlens.motion_labeler import label  # noqa: F401
