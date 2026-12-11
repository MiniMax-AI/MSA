"""Single-kernel TP4 decode Attention backend ("mega") for one or several requests per call.

One extension per range of requests per call (_build.EXTENSIONS); a call launches the kernel
instance of its request count once. Validation and launch parameters are shared with the
non-mega Attention kernels (attention._kernel_backend); the arenas belong to the TP context.

variant="long" (MegaAttentionBackend(variant), _build.LONG_FAMILY) selects the modules whose every
kernel instance compiles the context-parallel indexer mode; long_rule, long_variant_batches and
selects_long state the rule by which a host keeping one graph per variant picks the long modules
for a call. Both variants run on one context and give bitwise identical outputs.
"""

from inference.high_tps.msa_v1.attention import _kernel_backend
from inference.high_tps.msa_v1.mega_attention import _build


def multi_token_workspace(device, max_tokens):
    """(Requested TP4 workspace bytes, mailbox reset) of a context with max_tokens rows;
    the mega extension serving max_tokens / 8 requests sizes and resets the multi-token mailbox
    regions (attention._kernel_backend.multi_token_workspace)."""
    return _kernel_backend.multi_token_workspace(_build.FAMILY, device, max_tokens)


def long_rule(device, batch):
    """The long module's context-parallel rule for `batch` requests, (min_pages, per_request) (the
    module's cp4_rule): a request whose history pages reach min_pages (per request; summed over the
    call's requests when per_request is False) is scored context-parallel on a context with peer
    mappings. The separate long builds' rules are per request: 2048 history pages at 9-12 requests,
    and one threshold for 17-32 requests, the build's MEGA_ATTENTION_CP4_MIN_PAGES (2048,
    _build.LONG_FAMILY). The long module of every other request count is the default module, whose
    own rule this is (4608 pages at 1 request, 12288 over both requests of a 2-request call, 2048
    per request at 3-8 and 13-16); a host keeps one graph for those request counts
    (long_variant_batches)."""
    extension = _build.LONG_FAMILY.extension_for(batch)
    module = _build.LONG_FAMILY.get_extension_module(extension, device)
    min_pages, per_request = module.cp4_rule(batch)
    return int(min_pages), bool(per_request)


def long_variant_batches(device):
    """Request counts a host serves with a graph per variant: their long module is a separate build
    and their default kernel instance has no context-parallel mode (cp4_rule min_pages 0), so only
    the long module scores long requests context-parallel (10-12 and 17-32). Every other request
    count needs one graph: its default module runs the mode itself (1-9, 13-16: every mega module
    binds cp4_rule)."""
    batches = []
    for extension in _build.LONG_FAMILY.extensions:
        if extension.variant is not None:
            default = _build.FAMILY.get_extension_module(_build.FAMILY.by_tree[extension.tree], device)
            batches += [batch for batch in extension.batches if default.cp4_rule(batch)[0] == 0]
    return tuple(batches)


def history_pages(kv):
    """History pages of a request of KV length kv (the kernels' history_pages): its 128-token pages
    but the last, 0 when it sees at most 16 pages."""
    pages = (kv + 127) // 128
    return pages - 1 if pages > 16 else 0


def rule_selects(rule, kv_lens):
    """Whether a call whose requests have the KV lengths kv_lens reaches `rule` = (min_pages,
    per_request) (long_rule): the history pages of some request, or of all requests together when
    per_request is False, reach min_pages."""
    min_pages, per_request = rule
    pages = [history_pages(kv) for kv in kv_lens]
    return (max(pages) if per_request else sum(pages)) >= min_pages


def selects_long(device, batch, kv_lens):
    """A host's choice for one call of `batch` requests with the KV lengths kv_lens: the long variant
    when `batch` has a graph per variant (long_variant_batches) and the call reaches the long module's
    rule (rule_selects); the default modules otherwise."""
    return batch in long_variant_batches(device) and rule_selects(long_rule(device, batch), kv_lens)


class MegaAttentionBackend(_kernel_backend.KernelAttentionBackend):
    """One launch per run(); the kernel instances keep their counters in the context's arena of
    their request count (a variant's instances in their own arenas)."""

    def __init__(self, variant=None):
        super().__init__(_build.family_for(variant))
