// The only task that needs a GPU, and the only one the 15.6 GB of weights are staged into.
// Every other process in this pipeline runs on CPU and stages the ~150 MB assets alone.
process GENERATE {
    tag "${shard.simpleName}"
    label 'gpu'
    container params.container_vllm

    publishDir params.outdir, mode: 'copy', pattern: 'raw/**'

    input:
    path shard
    path budget
    path model
    path assets
    path custom_decoder
    val  decoder_args

    output:
    path 'raw/generations/part-*.jsonl.gz', emit: generations
    path 'raw/smoke_test-*.json'          , emit: smoke
    path 'versions.yml'                   , emit: versions

    script:
    // The assets are staged here too: the start-up smoke test builds its reference prompt
    // from them before the shard is generated.
    def model_env = model
        ? "export CELLGEMMA_MODEL_DIR=\"\$PWD/${model}\""
        : '# mock backend: the weights are not staged and no GPU is used'
    def custom   = custom_decoder ? "--custom-decoder ${custom_decoder}" : ''
    def mock     = params.mock_generate ? '--mock' : ''
    def max_seqs = params.max_num_seqs  ? "--max-num-seqs ${params.max_num_seqs}" : ''
    def eager    = params.enforce_eager ? '--enforce-eager' : ''
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"
    ${model_env}

    cg_generate.py \\
        --shard ${shard} \\
        --budget ${budget} \\
        ${decoder_args} \\
        ${custom} \\
        --gpu-memory-utilization ${params.gpu_memory_utilization} \\
        ${max_seqs} \\
        ${eager} \\
        ${mock} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
        vllm: \$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo 'not installed')
    END_VERSIONS
    """
}
