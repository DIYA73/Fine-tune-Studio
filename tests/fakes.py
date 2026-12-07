"""Stand-ins for the embedding model, so retrieval can be tested in milliseconds."""
import zlib

import torch
import torch.nn.functional as F

from studio import evaluation

DIMENSIONS = 256

DOCS = """# Plans

The Starter plan costs 12 dollars per month. The Team plan costs 49 dollars per month for up to 10 seats.

## Support

Support is available Monday to Friday, 9am to 5pm UTC.

## Security

Daily backups are kept for 30 days.
"""


def hash_embed(texts, name, kind):
    """A fake embedding model: every word is hashed into one of 256 slots, so two texts that share
    words point in similar directions. It is not smart, but it is deterministic and instant."""
    vectors = torch.zeros(len(texts), DIMENSIONS)
    for row, text in enumerate(texts):
        for word in evaluation.normalize(text).split():
            vectors[row, zlib.crc32(word.encode()) % DIMENSIONS] += 1
    return F.normalize(vectors, dim=1)
