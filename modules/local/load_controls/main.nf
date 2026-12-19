process LOAD_CONTROLS {
    label 'process_low'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'controls/controls_used.*'

    input:
    path(control_profiles, stageAs: 'profiles/*')
    path custom_decoder
    path assets
    val  control_source
    val  decoder_args

    output:
    path 'controls/resolved'       , emit: resolved
    path 'controls/controls_used.*', emit: used
    path 'versions.yml'            , emit: versions

    script:
    def custom = custom_decoder ? "--custom-decoder ${custom_decoder}" : ''
    def source = control_source == 'profiles'
        ? '--control-source profiles --control-profiles profiles/*.json'
        : "--control-source bundled --bundled-cells ${params.bundled_cells}"
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_load_controls.py \\
        ${source} \\
        ${decoder_args} \\
        ${custom} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
