"""Closed tool-domain schemas for same-owned independently accepted proofs."""


def intermediate_source(source, tool,*,local_endpoint=None,context=None,identity_records=None,identity_domains=None,check=lambda:None):
    from spinor_mcts.dataio.cut_dag import CutDAG
    from spinor_mcts.evaluation.generic_closure import guard_dag
    from .candidates import native_record_cost
    if tool.get('kind')=='generic-chart-v1':
        fields={'anchors','arithmetic_capacity','coefficients','endpoint','kind','mapping','parameters','scope','source','source_only','templates','version','workers'}
        if (set(tool)!=fields or tool['source']!=source.digest or tool['source_only'] is not True
                or tool['templates'] is not False or tool['version']!='source-derived-chart-v35-preloaded-isolated-chart-v14'
                or tool['scope']!='exact identity on the certified chart and common denominator domain; global extension not certified'):
            raise ValueError('unknown generic chart source/proof contract')
        if local_endpoint is None or context is None or identity_records is None:
            raise ValueError('generic chart needs an independently reconstructed full-field identity')
        if tool['endpoint']!=local_endpoint.digest:raise ValueError('generic chart local endpoint binding')
        from .expressions import decode_dag
        from .moves import signature
        from .native_grading import check_restoration
        from .momentum_ideal import prove
        from .momentum_ideal_certificate import verify
        left,sc=decode_dag(source.record);right,ec=decode_dag(local_endpoint.record)
        if signature(sc)!=signature(context) or signature(ec)!=signature(context):
            raise ValueError('generic chart complete original momentum context differs')
        if identity_domains is not None:
            if type(identity_domains) is not list:
                raise ValueError('explicit mutable complete identity-domain registry required')
            from .projective_identity import prove as prove_projective
            record,domains=prove_projective(source,local_endpoint,context,check=check)
            # Publish nothing until the complete exact identity has passed.
            identity_records.append(record);identity_domains.extend(domains)
            return None
        grading=check_restoration(source.record,local_endpoint.record)
        witness=prove(left,right,context,check=check)
        if witness is None:raise ValueError('generic chart full-field identity not proved by exact momentum ideal')
        verification=verify(left,right,context,witness,check=check)
        identity_records.append(dict(schema='spinor-egraph-independent-Native-chart-identity-v1',
            source=source.digest,endpoint=local_endpoint.digest,witness=witness,verification=verification,
            grading=grading,Native_chart_gauge_conditions_required=False,
            scope='alternative full-field identity modulo complete declared momenta; source/local-endpoint inverse domains still retained; not a proof of chart lifting'))
        return None
    if tool.get('schema')=='context-closure-dag-v2':
        if set(tool)!={'coverage_incomplete','endpoint','events','intermediate_guards','reason','schema','source','status'}:
            raise ValueError('unknown closure tool fields')
        if (tool['source']!=source.digest or tool['status'] not in ('completed','censored')
                or tool['coverage_incomplete'] is not (tool['status']=='censored')):raise ValueError('closure source/status differs')
        if any(set(e)!={'endpoint','node','proof','source'} or e['proof'].get('schema')!='signed-schouten-closure-v1'
                or set(e['proof'])!={'actions','constraints','domain','elapsed_seconds','endpoint','reason','schema','source','status','tested_actions'} for e in tool['events']):
            raise ValueError('unknown closure event proof codec/fields')
        if sorted({g for e in tool['events'] for g in e['proof']['domain']})!=tool['intermediate_guards']:
            raise ValueError('missing intermediate closure condition')
        return guard_dag(source,tool)
    if tool.get('kind')=='factor-dominance-noop-v1':
        from spinor_mcts.evaluation.factor_dominance import verify as verify_exclusion
        if local_endpoint is None:raise ValueError('cost exclusion needs the actual endpoint')
        verify_exclusion(source,local_endpoint,tool,check)
        return None
    if tool.get('kind')!='factor-ring':raise ValueError('unsupported tool-specific domain codec')
    if (set(tool)!={'certificate','certificate_proof_seconds','completion_status','endpoint','kind','menu','producer_seconds','source'}
            or tool['source']!=source.digest or tool['completion_status'] not in ('completed','censored')):
        raise ValueError('unknown factor tool fields/source/status')
    def certificate(cert,endpoint):
        if (set(cert)!={'domain','endpoint','momentum_chart','new_guards','old_guards','schema','source'}
                or cert['schema']!='component-local-proof-v1' or cert['domain']!='original nonzero factors retained'
                or cert['momentum_chart'] is not False or cert['source']!=source.digest
                or cert['endpoint']!=CutDAG(endpoint).digest
                or any(type(cert[k]) is not int or cert[k]<0 for k in ('new_guards','old_guards'))):
            raise ValueError('unknown factor certificate/domain/chart')
    certificate(tool['certificate'],tool['endpoint']);menu=tool['menu']
    if (set(menu)!={'complete','maximum_nodes','rows','schema','selected','selection','source'}
            or menu['schema']!='factor-native-C-menu-v1' or menu['source']!=source.digest
            or menu['selection']!='minimum-actual-native-C;factor-on-tie'
            or type(menu['maximum_nodes']) is not int or not 0<menu['maximum_nodes']<=10000
            or [r['representation'] for r in menu['rows']]!=['cancel','factor']):
        raise ValueError('unknown factor menu domain/selection')
    complete=[]
    for row in menu['rows']:
        if row['status']=='completed':
            if set(row)!={'C','certificate','endpoint','representation','status'}:raise ValueError('unknown factor completed row fields')
            certificate(row['certificate'],row['endpoint'])
            if CutDAG(row['endpoint']).constraints!=source.constraints or row['C']!=native_record_cost(row['endpoint']):
                raise ValueError('factor menu constraints/actual quality differ')
            complete.append(row)
        elif row['status']=='censored':
            if set(row)!={'representation','status','reason'}:raise ValueError('unknown censored factor row fields')
        else:raise ValueError('unknown factor row status')
    if (not complete or menu['complete'] is not (len(complete)==2)
            or tool['completion_status']!=('completed' if len(complete)==2 else 'censored')):raise ValueError('factor menu completion differs')
    chosen=min(complete,key=lambda r:(r['C'],r['representation']!='factor'))
    if menu['selected']!=chosen['representation'] or tool['endpoint']!=chosen['endpoint'] or tool['certificate']!=chosen['certificate']:
        raise ValueError('factor selected endpoint differs from bound menu')
    # Free rational-ring proof introduces no momentum chart. All reachable
    # inverse bases of selected source/endpoint are retained by common_point.
    return None


def replayed_region_source(source,region):
    """Rebuild the actual owned tool input, including selected Add positions.

    The content digest binds the containing subtree. It is not the selected
    sub-sum digest for coupled/adjacent regions. The structural codec checks
    the complete region ID, root, occurrence and selection before extraction.
    """
    from spinor_mcts.dataio.bridge_regions import extract_region
    if 'positions' in region:
        slots=region['positions']
        if type(slots) is not list or not slots or any(type(i) is not int for i in slots):
            raise ValueError('exact region selection positions required')
    return extract_region(source,region)
