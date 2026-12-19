process TRAIN_DECODER {
    label 'process_medium'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'decoder/*'
    publishDir params.outdir, mode: 'copy', pattern: '{training_qc,holdout_fidelity}.*'
    publishDir params.outdir, mode: 'copy', pattern: '_index.json'

    input:
    path input_counts
    path assets

    output:
    path 'decoder/*'                      , emit: decoder
    path 'training_qc.*'                  , emit: qc
    path 'holdout_fidelity.*'             , emit: holdout, optional: true
    path '_index.json'                    , emit: manifest
    path 'versions.yml'                   , emit: versions

    script:
    def context  = params.context_column  ? "--context-column '${params.context_column}'"   : ''
    def symbol   = params.symbol_column   ? "--symbol-column '${params.symbol_column}'"     : ''
    def layer    = params.counts_layer    ? "--counts-layer '${params.counts_layer}'"       : ''
    def depth    = params.library_depth   ? "--library-depth ${params.library_depth}"       : ''
    def k        = params.pseudobulk_k    ? "--pseudobulk-k ${params.pseudobulk_k}"         : ''
    def deg      = params.deg_threshold   ? "--deg-threshold ${params.deg_threshold}"       : ''
    def holdout  = params.holdout_perturbations ? "--holdout-perturbations '${params.holdout_perturbations}'" : ''
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_train_decoder.py \\
        --input ${input_counts} \\
        --perturbation-column '${params.perturbation_column}' \\
        --control-value '${params.control_value}' \\
        ${context} \\
        ${symbol} \\
        ${layer} \\
        ${depth} \\
        ${k} \\
        ${deg} \\
        ${holdout} \\
        --seed ${params.seed} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
