"""Data pipeline: chunking, pretraining, and task fine-tuning datasets."""

from adamem.data.chunking import ChunkedDocument, chunk_token_ids
from adamem.data.pretraining import PretrainingDataset, pretraining_collate_fn
from adamem.data.task_data import (
    TaskDataset,
    build_task_collate_fn,
    find_answer_chunk_indices,
    register_format,
    task_collate_fn,
)

__all__ = [
    "ChunkedDocument",
    "chunk_token_ids",
    "PretrainingDataset",
    "pretraining_collate_fn",
    "TaskDataset",
    "build_task_collate_fn",
    "task_collate_fn",
    "find_answer_chunk_indices",
    "register_format",
]
