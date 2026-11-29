"""Google Colab support layer for the SegResNet / BraTS 2023 experiment.

Nothing in the research code (``braintumor.model``, ``braintumor.data``, ``braintumor.train``, ``braintumor.metrics`` ...) is changed:
this package *reuses* it and adds what a long, interruptible, Drive-backed Colab run needs:

``paths``          the persistent Drive layout and atomic file helpers
``hardware``       GPU / system detection, compatibility checks, configuration advice
``synapse_data``   token handling and a resumable, verified Synapse download (no deprecated client calls)
``dataset_prep``   extraction, case discovery, label/geometry scan, dataset manifest, group-aware patient split
``checkpointing``  atomic + verified checkpoints (latest / periodic / best), RNG state, resume discovery
``trainer``        the training / validation engine with CSV + TensorBoard + GPU monitoring and automatic resume
``evaluation``     per-patient Dice / precision / recall / HD95 and the test-set usage guard
``viz``            curves and qualitative figures

Import the submodules you need explicitly; importing this package is cheap and does not import torch.
"""
