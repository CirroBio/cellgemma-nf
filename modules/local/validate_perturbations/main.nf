process VALIDATE_PERTURBATIONS {
    label 'process_low'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'inputs/*'

    input:
    path(perturbations, stageAs: 'structured/*')
    path(perturbations_file, stageAs: 'picked/*')
    path custom_decoder
    path assets
    val  decoder_args

    output:
    path 'inputs/perturbations.csv', emit: perturbations
    path 'inputs/rejected.csv'     , emit: rejected, optional: true
    path 'inputs/validation.json'  , emit: validation
    path 'versions.yml'            , emit: versions

    script:
    def table  = perturbations      ? "--perturbations ${perturbations}"           : ''
    def picked = perturbations_file ? "--perturbations-file ${perturbations_file}" : ''
    def custom = custom_decoder     ? "--custom-decoder ${custom_decoder}"         : ''
    def smiles = params.resolve_smiles_online ? '--resolve-smiles-online' : ''
    // Checked here, not only in DECODE_SCORE: that task runs after GENERATE, so a
    // transposed symbol there is found only once the GPU bill is already spent.
    def readout = params.readout_genes ? "--readout-genes '${params.readout_genes}'" : ''
    // Only evaluate claims an accuracy number, so only evaluate has a training set to be
    // flattered by. Predicting with a decoder on conditions it was fitted to is fine.
    def overlap = params.mode == 'evaluate' ? '--refuse-training-overlap' : ''
    """
    export CELLGEMMA_ASSETS_DIR="\$PWD/${assets}"

    cg_validate_perturbations.py \\
        ${table} \\
        ${picked} \\
        ${decoder_args} \\
        ${custom} \\
        ${smiles} \\
        ${readout} \\
        ${overlap} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
