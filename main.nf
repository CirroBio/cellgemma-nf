#!/usr/bin/env nextflow
/*
 * nf-cellgemma: wrap Google DeepMind's CellGemma as four Cirro processes.
 *
 * One entry script, dispatching on params.mode, because each Cirro process-input.json
 * supplies the mode as a literal.
 */

import groovy.json.JsonOutput

include { VALIDATE_PERTURBATIONS } from './modules/local/validate_perturbations/main'
include { BUILD_PROFILES         } from './modules/local/build_profiles/main'
include { LOAD_CONTROLS          } from './modules/local/load_controls/main'
include { BUILD_PROMPTS          } from './modules/local/build_prompts/main'
include { GENERATE               } from './modules/local/generate/main'
include { DECODE_SCORE           } from './modules/local/decode_score/main'
include { AGGREGATE              } from './modules/local/aggregate/main'
include { EXPLORER               } from './modules/local/explorer/main'
include { EVALUATE               } from './modules/local/evaluate/main'
include { TRAIN_DECODER          } from './modules/local/train_decoder/main'

/*
 * Parameters
 *
 * Cirro passes list parameters as lists; a command line passes them as one comma-separated
 * string. Both are accepted here so a run can be reproduced outside the portal.
 */
def asList(value) {
    if (!value) {
        return []
    }
    return value instanceof List ? value : value.toString().split(',').collect { it.trim() }.findAll()
}

/*
 * The Control Profiles picker hands back one folder from a profiles run, which writes its
 * profiles to controls/profiles/<profile_id>.json. Picking the dataset, the controls folder or
 * the profiles folder itself are all reasonable things to do, so look at each depth, most
 * specific first: a bare *.json sweep from the dataset root would also collect whatever else
 * the run wrote at that level.
 */
def controlProfileFiles(dir) {
    def base = dir.toString().replaceAll('/+$', '')
    def found = ["${base}/controls/profiles/*.json", "${base}/profiles/*.json", "${base}/*.json"]
        .findResult { pattern -> file(pattern) ?: null }
    if (!found) {
        error "No control profile .json files under ${base}. Pick a Build Control Profiles run - " +
              "the dataset itself, or its controls/profiles folder."
    }
    return found instanceof List ? found : [found]
}

// A custom decoder replaces the built-in name. Its directory is staged per task, so the
// --custom-decoder flag is added by each module from its own staged copy, not from here.
depth_and_k = [
    params.library_depth ? "--library-depth ${params.library_depth}" : null,
    params.pseudobulk_k  ? "--pseudobulk-k ${params.pseudobulk_k}"   : null,
]
decoder_args = ([params.custom_decoder ? null : "--decoder ${params.decoder}"] + depth_and_k).findAll().join(' ')

/*
 * Reference data. The assets (~150 MB: decoder weights, bundled controls, knowledge-graph
 * sentences, tokenizer) are staged into every task. The model (~15.6 GB) is named only as
 * an input of GENERATE, so no CPU task ever pays to stage it.
 */
ch_assets        = params.assets_dir     ? file(params.assets_dir, checkIfExists: true)     : []
ch_model         = params.model_dir      ? file(params.model_dir, checkIfExists: true)      : []
ch_custom_decoder = params.custom_decoder ? file(params.custom_decoder, checkIfExists: true) : []
ch_template      = file("${projectDir}/assets/explorer", checkIfExists: true)

ch_provenance = Channel
    .of(JsonOutput.prettyPrint(JsonOutput.toJson(runProvenance())))
    .collectFile(name: 'provenance.json', storeDir: params.outdir)
    .first()

def runProvenance() {
    [
        pipeline: [
            name    : workflow.manifest.name,
            version : workflow.manifest.version,
            revision: workflow.revision,
            commit  : workflow.commitId,
            run_name: workflow.runName,
            session : workflow.sessionId.toString(),
            started : workflow.start.toString(),
        ],
        containers: [
            cpu: params.container_tools,
            gpu: params.container_vllm,
        ],
        references: [
            assets_dir: params.assets_dir,
            model_dir : params.model_dir,
        ],
        generation: [
            replicates            : params.replicates,
            max_new_tokens        : params.max_new_tokens,
            base_seed             : params.seed,
            gpu_memory_utilization: params.gpu_memory_utilization,
            max_num_seqs          : params.max_num_seqs,
            enforce_eager         : params.enforce_eager,
            mock_backend          : params.mock_generate,
        ],
        // Credit that has to travel with the data, not only sit in documentation a reader
        // may never open. STRING asks for its source and version in the metadata
        // accompanying any derived file; Google does not disclose which release it used,
        // so that is recorded as unknown rather than guessed.
        // Replogle 2022 and EmeraldBay are the other two CC BY 4.0 sources in
        // the chain, so they are named here too. The remaining decoder sources carry no
        // attribution condition; every source is listed in ATTRIBUTION.md beside the
        // hosted model.
        attribution: [
            [
                source : 'CellGemma (google/cellgemma-e4b)',
                licence: 'Apache-2.0',
                url    : 'https://huggingface.co/google/cellgemma-e4b',
            ],
            [
                source : 'STRING protein-protein association database',
                licence: 'CC BY 4.0',
                url    : 'https://string-db.org',
                version: 'not disclosed by Google',
                note   : 'Google DeepMind transformed STRING interaction records into the ' +
                         'natural-language sentences used in CellGemma prompts. Credited as a ' +
                         'data source; no endorsement by the STRING Consortium is implied.',
            ],
            [
                source : 'Replogle et al. 2022 genome-scale Perturb-seq',
                licence: 'CC BY 4.0',
                url    : 'https://doi.org/10.25452/figshare.plus.20029387.v1',
                note   : 'One of the two sources behind the bundled control profiles in ' +
                         'controls_sample.json. The other, Tahoe-100M, is CC0 1.0 and ' +
                         'carries no attribution condition.',
            ],
            [
                source : 'EmeraldBay',
                licence: 'CC BY 4.0',
                url    : 'https://huggingface.co/datasets/tahoebio/EmeraldBay',
                note   : 'Source data behind the emeraldbay decoder.',
            ],
        ],
        parameters: params.findAll { key, value -> value != null },
    ]
}

def validateParams() {
    if (!params.assets_dir) {
        error 'assets_dir is required: it holds the decoders, bundled controls and tokenizer.'
    }
    if (params.mode in ['profiles', 'evaluate', 'train-decoder'] && !params.input) {
        error "mode '${params.mode}' needs --input: an .h5ad or 10x .h5 of raw counts."
    }
    if (params.mode in ['predict', 'evaluate'] && !params.model_dir && !params.mock_generate) {
        error "mode '${params.mode}' needs --model_dir: GENERATE loads the weights from it."
    }
    if (params.mode == 'predict' && params.control_source == 'profiles' && !params.control_profiles) {
        error 'control_source is "profiles" but no control_profiles folder was picked.'
    }
    if (params.mode == 'evaluate' && !params.perturbation_map) {
        error 'mode "evaluate" needs --perturbation_map: it names the perturbation each obs label is.'
    }
}

/*
 * The shared prediction chain: prompts to scored shards to tables. Used by predict, and by
 * evaluate, which runs the same predictions against perturbations it also observed.
 */
workflow PREDICTION_CHAIN {
    take:
    perturbations    // value channel, path: inputs/perturbations.csv
    controls         // value channel, path: controls/resolved

    main:
    BUILD_PROMPTS(perturbations, controls, ch_custom_decoder, ch_assets, decoder_args)

    // One GPU task per shard, so -resume restarts at shard granularity: the raw generations
    // already written are kept and only the shards that did not finish are rerun.
    GENERATE(
        BUILD_PROMPTS.out.shards.flatten(),
        BUILD_PROMPTS.out.budget,
        ch_model,
        ch_assets,
        ch_custom_decoder,
        decoder_args,
    )

    DECODE_SCORE(
        GENERATE.out.generations,
        controls,
        perturbations,
        ch_custom_decoder,
        ch_assets,
        decoder_args,
    )

    ch_scored = DECODE_SCORE.out.scored.collect()

    AGGREGATE(ch_scored, ch_custom_decoder, ch_assets, ch_provenance, decoder_args)
    EXPLORER(ch_template, AGGREGATE.out.explorer_data)

    emit:
    scored   = ch_scored
    versions = BUILD_PROMPTS.out.versions
        .mix(GENERATE.out.versions, DECODE_SCORE.out.versions, AGGREGATE.out.versions, EXPLORER.out.versions)
}

workflow MODE_PROFILES {
    main:
    def decoders_arg = ([
        params.custom_decoder ? null : "--decoders ${asList(params.decoders).join(',')}",
    ] + depth_and_k).findAll().join(' ')

    def filter_args = [
        params.control_filter_column ? "--control-filter-column '${params.control_filter_column}'" : null,
        asList(params.control_filter_values)
            ? "--control-filter-values '${asList(params.control_filter_values).join(',')}'" : null,
        asList(params.group_by) ? "--group-by '${asList(params.group_by).join(',')}'" : null,
    ].findAll().join(' ')

    BUILD_PROFILES(
        file(params.input, checkIfExists: true),
        ch_custom_decoder,
        ch_assets,
        decoders_arg,
        filter_args,
    )
    EXPLORER(ch_template, BUILD_PROFILES.out.explorer_data)

    emit:
    versions = BUILD_PROFILES.out.versions.mix(EXPLORER.out.versions)
}

workflow MODE_PREDICT {
    main:
    VALIDATE_PERTURBATIONS(
        params.perturbations      ? file(params.perturbations, checkIfExists: true)      : [],
        params.perturbations_file ? file(params.perturbations_file, checkIfExists: true) : [],
        ch_custom_decoder,
        ch_assets,
        decoder_args,
    )

    LOAD_CONTROLS(
        params.control_source == 'profiles' ? controlProfileFiles(params.control_profiles) : [],
        ch_custom_decoder,
        ch_assets,
        params.control_source,
        decoder_args,
    )

    PREDICTION_CHAIN(
        VALIDATE_PERTURBATIONS.out.perturbations,
        LOAD_CONTROLS.out.resolved,
    )

    emit:
    versions = VALIDATE_PERTURBATIONS.out.versions
        .mix(LOAD_CONTROLS.out.versions, PREDICTION_CHAIN.out.versions)
}

workflow MODE_EVALUATE {
    main:
    def observed  = file(params.input, checkIfExists: true)
    def label_map = file(params.perturbation_map, checkIfExists: true)

    def decoders_arg = ([
        params.custom_decoder ? null : "--decoders ${params.decoder}",
    ] + depth_and_k).findAll().join(' ')

    // The control arm of the observed data is the control this run predicts against, so the
    // profile filter is the perturbation column set to the control value.
    def filter_args = "--control-filter-column '${params.perturbation_column}' " +
        "--control-filter-values '${params.control_value}'"

    BUILD_PROFILES(observed, ch_custom_decoder, ch_assets, decoders_arg, filter_args)

    VALIDATE_PERTURBATIONS(label_map, [], ch_custom_decoder, ch_assets, decoder_args)

    LOAD_CONTROLS(
        BUILD_PROFILES.out.profiles.collect(),
        ch_custom_decoder,
        ch_assets,
        'profiles',
        decoder_args,
    )

    ch_controls = LOAD_CONTROLS.out.resolved

    PREDICTION_CHAIN(VALIDATE_PERTURBATIONS.out.perturbations, ch_controls)

    EVALUATE(
        observed,
        label_map,
        PREDICTION_CHAIN.out.scored,
        ch_controls,
        ch_custom_decoder,
        ch_assets,
        decoder_args,
    )

    emit:
    versions = BUILD_PROFILES.out.versions
        .mix(VALIDATE_PERTURBATIONS.out.versions, LOAD_CONTROLS.out.versions,
             PREDICTION_CHAIN.out.versions, EVALUATE.out.versions)
}

workflow MODE_TRAIN_DECODER {
    main:
    TRAIN_DECODER(file(params.input, checkIfExists: true), ch_assets)

    emit:
    versions = TRAIN_DECODER.out.versions
}

workflow {
    validateParams()

    def versions = Channel.empty()
    if (params.mode == 'profiles') {
        MODE_PROFILES()
        versions = MODE_PROFILES.out.versions
    }
    else if (params.mode == 'predict') {
        MODE_PREDICT()
        versions = MODE_PREDICT.out.versions
    }
    else if (params.mode == 'evaluate') {
        MODE_EVALUATE()
        versions = MODE_EVALUATE.out.versions
    }
    else if (params.mode == 'train-decoder') {
        MODE_TRAIN_DECODER()
        versions = MODE_TRAIN_DECODER.out.versions
    }
    else {
        error "Unknown mode '${params.mode}'. Expected one of: profiles, predict, evaluate, train-decoder."
    }

    versions
        .map { it.text }
        .unique()
        .collectFile(name: 'software_versions.yml', storeDir: "${params.outdir}/pipeline_info", sort: true)
}
