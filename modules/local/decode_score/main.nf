process DECODE_SCORE {
    tag "${generations.simpleName}"
    label 'process_medium'
    container params.container_tools

    input:
    path generations
    path controls
    path perturbations
    path custom_decoder
    path assets
    val  decoder_args

    output:
    path 'scored/part-*.jsonl', emit: scored
    path 'versions.yml'       , emit: versions

    script:
    def custom   = custom_decoder ? "--custom-decoder ${custom_decoder}" : ''
    def readouts = params.readout_genes ? "--readout-genes '${params.readout_genes}'" : ''
    // AGGREGATE trims to 100 genes per direction for a targeted run and 25 for a screen.
    def top_genes = params.output_detail == 'screen' ? 25 : 100
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_decode_score.py \\
        --generations ${generations} \\
        --controls-dir ${controls} \\
        --perturbations ${perturbations} \\
        ${decoder_args} \\
        ${custom} \\
        ${readouts} \\
        --top-genes ${top_genes} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
