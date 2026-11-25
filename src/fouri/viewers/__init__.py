"""The napari editors for a well's segmentation masks, hand alignment, and artifact masks.

Each editor opens a napari viewer on a well: `SegmentationViewer` (`fouri.viewers.segmentation`) for
the label (segmentation mask) files, `AlignmentViewer` (`fouri.viewers.alignment`) for hand
alignment, and `ArtifactViewer` (`fouri.viewers.artifacts`) for artifact masks.
`python -m fouri.viewers` opens an editor as a separate program (`fouri.viewers.__main__`). The
package exports `AlignmentViewer`. Importing the package imports napari.
"""

from fouri.viewers.alignment import AlignmentViewer

__all__ = ["AlignmentViewer"]
