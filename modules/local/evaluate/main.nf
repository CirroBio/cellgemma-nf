process EVALUATE {
    label 'process_high'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'evaluation/*'
    publishDir params.outdir, mode: 'copy', pattern: 'figures/*'
    publishDir params.outdir, mode: 'copy', pattern: '_index.json'

    input:
    path input_counts
    path perturbation_map
    path(scored, stageAs: 'scored/*')
    path controls
    path custom_decoder
    path assets
    val  decoder_args

    output:
    path 'evaluation/*' , emit: evaluation
    path 'figures/*'    , emit: figures, optional: true
    path '_index.json'  , emit: manifest
    path 'versions.yml' , emit: versions

    script:
    def custom = custom_decoder     ? "--custom-decoder ${custom_decoder}"      : ''
    def symbol = params.symbol_column ? "--symbol-column '${params.symbol_column}'" : ''
    def layer  = params.counts_layer  ? "--counts-layer '${params.counts_layer}'"   : ''
    def min_c  = params.min_cells     ? "--min-cells ${params.min_cells}"           : ''
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_evaluate.py \\
        --input ${input_counts} \\
        --perturbation-column '${params.perturbation_column}' \\
        --control-value '${params.control_value}' \\
        --perturbation-map ${perturbation_map} \\
        --predictions-dir scored \\
        --controls-dir ${controls} \\
        ${decoder_args} \\
        ${custom} \\
        ${symbol} \\
        ${layer} \\
        ${min_c} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
