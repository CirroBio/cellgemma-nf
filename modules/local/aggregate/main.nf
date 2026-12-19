process AGGREGATE {
    label 'process_high'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'tables/*'
    publishDir params.outdir, mode: 'copy', pattern: 'predictions/*.h5ad'
    publishDir params.outdir, mode: 'copy', pattern: 'figures/*'
    publishDir params.outdir, mode: 'copy', pattern: 'explorer/data/**'
    publishDir params.outdir, mode: 'copy', pattern: 'README.md'
    publishDir params.outdir, mode: 'copy', pattern: '_index.json', enabled: params.mode == 'predict'

    input:
    path(scored, stageAs: 'scored/*')
    path custom_decoder
    path assets
    path provenance
    val  decoder_args

    output:
    path 'tables/*'                , emit: tables
    path 'predictions/*.h5ad'      , emit: predictions
    path 'figures/*'               , emit: figures, optional: true
    path 'explorer/data/*.js'      , emit: explorer_data
    path 'explorer/data/pert/*.js' , emit: explorer_pert, optional: true
    path 'README.md'               , emit: readme
    path '_index.json'             , emit: manifest
    path 'versions.yml'            , emit: versions

    script:
    def custom   = custom_decoder ? "--custom-decoder ${custom_decoder}" : ''
    def readouts = params.readout_genes ? "--readout-genes '${params.readout_genes}'" : ''
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_aggregate.py \\
        --scored-dir scored \\
        ${decoder_args} \\
        ${custom} \\
        ${readouts} \\
        --output-detail ${params.output_detail ?: 'auto'} \\
        --provenance ${provenance} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
