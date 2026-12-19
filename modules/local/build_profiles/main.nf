process BUILD_PROFILES {
    label 'process_medium'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'controls/**'
    publishDir params.outdir, mode: 'copy', pattern: 'explorer/data/*.js'
    // Three processes can write _index.json; only the terminal one of each mode publishes it.
    publishDir params.outdir, mode: 'copy', pattern: '_index.json', enabled: params.mode == 'profiles'

    input:
    path input_counts
    path custom_decoder
    path assets
    val  decoder_args
    val  filter_args

    output:
    path 'controls/profiles/*.json'      , emit: profiles
    path 'controls/control_profiles.h5ad', emit: h5ad
    path 'controls/*.{csv,parquet}'      , emit: qc
    path 'explorer/data/*.js'            , emit: explorer_data
    path '_index.json'                   , emit: manifest
    path 'versions.yml'                  , emit: versions

    script:
    def custom  = custom_decoder       ? "--custom-decoder ${custom_decoder}"        : ''
    def symbol  = params.symbol_column ? "--symbol-column '${params.symbol_column}'" : ''
    def layer   = params.counts_layer  ? "--counts-layer '${params.counts_layer}'"   : ''
    def profile = params.profile_mode  ? "--profile-mode ${params.profile_mode}"     : ''
    def micro_k = params.micro_k       ? "--micro-k ${params.micro_k}"               : ''
    def min_c   = params.min_cells     ? "--min-cells ${params.min_cells}"           : ''
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_build_profiles.py \\
        --input ${input_counts} \\
        ${decoder_args} \\
        ${custom} \\
        ${symbol} \\
        ${layer} \\
        ${filter_args} \\
        ${profile} \\
        ${micro_k} \\
        ${min_c} \\
        --seed ${params.seed} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
