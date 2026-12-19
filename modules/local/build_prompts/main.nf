process BUILD_PROMPTS {
    label 'process_medium'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'inputs/rejected_length.csv'

    input:
    path perturbations
    path controls
    path custom_decoder
    path assets
    val  decoder_args

    output:
    path 'prompts/shard-*.jsonl.gz'   , emit: shards
    path 'prompts/budget.json'        , emit: budget
    path 'prompts/prompt_index.csv'   , emit: index
    path 'inputs/rejected_length.csv' , emit: rejected, optional: true
    path 'versions.yml'               , emit: versions

    script:
    def custom = custom_decoder ? "--custom-decoder ${custom_decoder}" : ''
    // shard_size is an integer where 0 means "let the script size the shards"; the script
    // spells that 'auto'. Shard size is also the -resume granularity of the GPU step.
    def shard_size = params.shard_size ?: 'auto'
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_build_prompts.py \\
        --perturbations ${perturbations} \\
        --controls-dir ${controls} \\
        ${decoder_args} \\
        ${custom} \\
        --replicates ${params.replicates} \\
        --max-new-tokens ${params.max_new_tokens} \\
        --seed ${params.seed} \\
        --shard-size ${shard_size} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
