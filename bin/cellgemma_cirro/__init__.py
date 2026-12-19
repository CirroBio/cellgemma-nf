"""Cirro-side code for the CellGemma pipeline: inputs, outputs and the things Cirro needs.

``cellgemma_kit`` (vendored, Apache-2.0) owns the model's own semantics - prompt format,
decoder arithmetic, normalization. This package owns everything around it: reading the
file types Cirro's upstream pipelines produce, resolving decoders including user-supplied
ones, writing outputs that the portal and a browser can read, and training a decoder.
"""

__version__ = "1.0.0"

# Quoted verbatim in the run form, the outputs README, the Explorer and every provenance
# record. The model card states research use only; this is how that reaches a user.
# Acknowledging the mark as Google's is what distinguishes nominative use from
# appropriation, "sponsored" is a distinct theory from affiliation and endorsement, and
# "not a Google product" answers the confusion the catalog naming invites.
RESEARCH_USE_NOTICE = (
    "Research use only. CellGemma outputs are computational hypotheses requiring laboratory "
    "validation; not for clinical diagnosis, patient care or medical decisions.\n\n"
    "This pipeline runs CellGemma, a model developed and released by Google DeepMind under "
    "the Apache License 2.0. \"CellGemma\" and \"Gemma\" are marks of Google LLC, used here "
    "only to identify the model this pipeline runs. This pipeline is not a Google product. "
    "Cirro is not affiliated with, endorsed by, or sponsored by Google."
)

# STRING's terms ask for credit, its version, and notice of any changes, in the metadata
# that travels with derived data rather than only in documentation - so the credit belongs
# here, where it reaches provenance.json, and not only in the process READMEs. Google does
# not disclose which STRING release it used, so that limit is stated rather than guessed.
CITATION = (
    "Wang, Mahmoudieh et al., \"Predicting Transcriptional Responses to Diverse Perturbations "
    "with CellGemma,\" Google DeepMind technical report, December 2026. "
    "https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf\n\n"
    "Gene and cytokine perturbations are described using sentences derived from the STRING "
    "protein-protein association database (Szklarczyk et al., Nucleic Acids Research "
    "51(D1):D638-D646, 2023; https://string-db.org), used under CC BY 4.0. Google DeepMind "
    "transformed STRING's interaction records into the natural-language sentences used in "
    "CellGemma's prompts; the STRING release used was not disclosed by Google. STRING is "
    "credited as a data source; this does not imply endorsement by the STRING Consortium."
)
