from __future__ import annotations

import logging
import pickle

from submitit.core.utils import JobPaths


def add_timestamp_id_to_submission_pickle(
    slurm_folder: str, slurm_job_id: str, timestamp_id: str
):
    submission_pickle_path = JobPaths(
        folder=slurm_folder, job_id=slurm_job_id
    ).submitted_pickle
    try:
        with open(str(submission_pickle_path), "rb") as f:
            pkl = pickle.load(f)
            pkl.args[0]["timestamp_id"] = timestamp_id
        with open(str(submission_pickle_path), "wb") as f:
            pickle.dump(pkl, f)
    except Exception as e:
        logging.warn(f"Couldn't modify the submission pickle with error: {e}")
