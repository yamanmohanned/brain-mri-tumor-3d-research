"""Unified tumour model: segmentation + classification + measurement + report + 3D, trained with patient-level cross-validation.

Nothing in this package changes the earlier experiments: the glioma checkpoint is only ever READ (it initialises the segmentation part), and every
unified run writes into its own experiment folder.
"""
