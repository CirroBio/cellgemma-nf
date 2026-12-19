process EXPLORER {
    label 'process_low'
    container params.container_tools

    publishDir params.outdir, mode: 'copy', pattern: 'index.html'
    publishDir params.outdir, mode: 'copy', pattern: 'explorer/*.{js,css}'

    input:
    // The site template is staged rather than read from ${projectDir}: a task container
    // sees the work directory, not the pipeline checkout.
    path(template, stageAs: 'template')
    // The data files the aggregate step wrote. cg_explorer.py refuses to copy the site
    // next to a missing summary.js, so they are an input rather than an ordering hint.
    path(explorer_data, stageAs: 'explorer/data/*')

    output:
    path 'index.html'        , emit: index
    path 'explorer/*.{js,css}', emit: site
    path 'versions.yml'      , emit: versions

    script:
    """
    cg_explorer.py \\
        --template ${template} \\
        --out-dir .

    cat <<-END_VERSIONS > versions.yml
    "${task.process}":
        python: \$(python3 --version | sed 's/Python //')
    END_VERSIONS
    """
}
