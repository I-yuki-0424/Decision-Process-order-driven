# Image of the interim paper: TeX Live from Debian, matplotlib/numpy pinned. Built and used by the Makefile when the host lacks them.
FROM python:3.12-slim@sha256:b18b261e1b4974b4f321451ad5251ded85abb22c2b8b262da527dda1d031ab30
RUN apt-get update \
 && apt-get install -y --no-install-recommends latexmk texlive-latex-recommended texlive-fonts-recommended lmodern \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir --root-user-action=ignore matplotlib==3.10.0 numpy==2.2.1
