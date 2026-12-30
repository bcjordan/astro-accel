"""Public spatial routines."""

from ._legacy.spatial import all_pairs as all_pairs
from ._legacy.spatial import available_backends as available_backends
from ._legacy.spatial import cone_join as cone_join
from ._legacy.spatial import deduplicate_sky as deduplicate_sky
from ._legacy.spatial import knn_sky as knn_sky
from ._legacy.spatial import propagate_pm as propagate_pm
from ._legacy.spatial import stream_hats_pruned as stream_hats_pruned
from ._spatial import OptixGatherPlan as OptixGatherPlan
from ._spatial import angular_pairs as angular_pairs
from ._spatial import clear_optix_cache as clear_optix_cache
from ._spatial import fof_knn as fof_knn
from ._spatial import optix_neighbors as optix_neighbors
