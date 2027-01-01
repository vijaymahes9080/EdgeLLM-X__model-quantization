"""Theoretical Qwen2.5-32B accounting; no model files needed."""
def qwen_budget(context=512, dictionary_rank=1024, embedding_rank=512):
    h,ff,kv,vocab,layers=5120,27648,1024,152064,64
    if not 1 <= dictionary_rank <= kv or not 1<=embedding_rank<=h or context<1:
        raise ValueError("Invalid rank or context")
    shapes=[(h,h),(kv,h),(kv,h),(h,h),(ff,h),(ff,h),(h,ff)]
    matrix_params=layers*sum(m*n for m,n in shapes)
    embedding_params=2*vocab*h
    other_params=layers*(2*h+h+2*kv)+h # RMSNorm + Q/K/V bias, final norm
    factors=sum((m+n)*dictionary_rank for m,n in shapes)
    programs=layers*len(shapes)*dictionary_rank
    embedding_factors=2*(vocab+h)*embedding_rank
    total=factors+programs+embedding_factors+other_params
    kv_bytes=2*layers*kv*context*2
    return dict(label="THEORETICAL_UNTESTED",dense_parameters=matrix_params+embedding_params+other_params,
        dense_bf16_bytes=2*(matrix_params+embedding_params+other_params),
        shared_factors=factors,layer_programs=programs,embedding_factors=embedding_factors,
        nonfactorized_parameters=other_params,model_payload_fp16_bytes=2*total,
        kv_fp16_bytes=kv_bytes,metadata_bytes=None,
        projection_macs_per_token=layers*sum((m+n)*dictionary_rank for m,n in shapes),
        output_projection_macs=(vocab+h)*embedding_rank)
