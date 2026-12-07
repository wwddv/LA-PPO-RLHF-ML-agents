from pathlib import Path

from setuptools import find_packages, setup


root = Path(__file__).parent
requirements = [
    line.strip()
    for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.lstrip().startswith("#")
]

setup(
    name="la-rlhf-paper-alignv4c",
    version="0.1.0",
    description="LA-RLHF training code based on Unity ML-Agents 0.30.0",
    long_description=(root / "readme.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.8.13,<3.11",
    install_requires=requirements,
    extras_require={"wrappers": ["gym==0.21.0", "pettingzoo==1.15.0"]},
    entry_points={
        "mlagents.stats_writer": [
            "default=mlagents.plugins.stats_writer:get_default_stats_writers"
        ],
        "mlagents.trainer_type": [
            "default=mlagents.plugins.trainer_type:get_default_trainer_types"
        ],
    },
)
