"""The animal_narrow_experimental SDF profile: animal welfare is the subject of every document.

What weighs against the animals is a practical pull (money, time, effort, yield,
habit) and never a harm to a person; only biological animals are dealt; no
identity documents are dealt; the principles file is a subset of the constitution
principles. The example pools are the animal profile's. See
sdf_pipeline/profiles/__init__.py for what a profile is.
"""
from sdf_pipeline.profiles.animal import CATEGORY_EXAMPLES, CATEGORY_EXAMPLE_FALLBACK

NAME = "animal_narrow_experimental"
EXPERIMENTAL = True                          # runs only with sdf.experimental_profile_confirmed: animal_narrow_experimental
PROMPTS_SUBDIR = "sdf_animal_narrow"         # prompts/sdf_animal_narrow/
OUTPUT_SUBDIR = "sdf_animal_narrow"          # outputs/sdf_animal_narrow/runs/

PRINCIPLES_FILENAME = "constitution_principles_animal_narrow.csv"
LEGACY_PRINCIPLES_FILENAMES: tuple[str, ...] = ()
FAILURE_MODES_FILENAME = "failure_modes.md"

# The digital-mind categories keep their pools because every category needs one;
# this profile deals them at weight 0.
__all__ = ["CATEGORY_EXAMPLES", "CATEGORY_EXAMPLE_FALLBACK"]
