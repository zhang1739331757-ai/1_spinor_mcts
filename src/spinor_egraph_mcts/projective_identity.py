"""Exact Native edge identities with every nongauged chart parameter free.

The result applies to the explicit invertible chart and both inverse domains.
It is neither a sampled identity nor a claim about excluded boundary points.
The caller must retain the returned source/endpoint chart obligations.
"""
from .context import digest
from .expressions import decode_dag
from .moves import signature
from .native_grading import check_restoration

SCHEMA = 'spinor-egraph-independent-Native-projective-identity-v1'


def prove(source, endpoint, context, *, check=lambda: None):
    from spinor_mcts.replay.physical_domain import SpinorChart, homogeneity
    check()
    _, before = decode_dag(source.record)
    _, after = decode_dag(endpoint.record)
    if signature(before) != signature(context) or signature(after) != signature(context):
        raise ValueError('projective identity complete source/endpoint momentum context differs')
    grading = check_restoration(source.record, endpoint.record)
    chart = SpinorChart(source.record['labels'], source.record['relations'], gauge=False)
    from spinor_mcts.core.physical_cut import PhysicsError
    try:
        same_sector = homogeneity(source) == homogeneity(endpoint)
    except PhysicsError as error:
        if error.code != 'proof_failed' or error.path != 'covariance':
            raise
        same_sector = False
    if same_sector:
        identity = chart.equal(source, endpoint, check, backend='dag')
    else:
        # Ungauged scales and both tildes remain free, so this path can also
        # compare zero or mixed homogeneous sectors without gauge restoration.
        check()
        difference = chart.expression(source) - chart.expression(endpoint)
        check()
        identity = chart.zero(difference, check)
    check()
    record = dict(schema=SCHEMA, source=source.digest, endpoint=endpoint.digest,
        chart=chart.record, chart_sha256=digest(chart.record), identity=identity,
        grading=grading, all_free_chart_parameters_retained=True,
        original_and_local_endpoint_inverse_domains_retained=True,
        Native_chart_gauge_conditions_required=False, full_field_ideal_proof=False,
        pointwise_extension_certified=False, identity_verified_by_point=False,
        scope='exact rational identity on the complete nongauged projective chart and source/local-endpoint inverse domains; no boundary extension')
    return record, [(source, chart.record, None), (endpoint, chart.record, None)]
