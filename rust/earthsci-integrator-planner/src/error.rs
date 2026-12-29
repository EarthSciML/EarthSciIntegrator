//! Refusals (spec/planner-errors.json, D79) and the planner's other errors.

/// The refusal codes of spec/planner-errors.json that this crate raises.
pub mod codes {
    pub const RUN_CONFIG_INVALID: &str = "run_config_invalid";
    pub const VERSION_UNSUPPORTED: &str = "version_unsupported";
    pub const TOY_MODEL_NOT_PLANNABLE: &str = "toy_model_not_plannable";
    pub const MODEL_LOAD_FAILED: &str = "model_load_failed";
    pub const SOLVER_EXTERNAL_MISMATCH: &str = "solver_external_mismatch";
    pub const MODEL_FLATTEN_FAILED: &str = "model_flatten_failed";
    pub const UNSUPPORTED_EVENT: &str = "unsupported_event";
    pub const UNSUPPORTED_PARAMETER_UPDATE: &str = "unsupported_parameter_update";
    pub const UNSUPPORTED_FORCING: &str = "unsupported_forcing";
    pub const UNSUPPORTED_FORCING_ADJOINT: &str = "unsupported_forcing_adjoint";
    pub const UNSUPPORTED_IC_ADJOINT: &str = "unsupported_ic_adjoint";
    pub const UNSUPPORTED_INDEX_SET: &str = "unsupported_index_set";
    pub const UNSUPPORTED_INITIALIZATION: &str = "unsupported_initialization";
    pub const UNSUPPORTED_MAP_PARAMETER_TARGET: &str = "unsupported_map_parameter_target";
    pub const MAP_PARAMETER_TARGET_INVALID: &str = "map_parameter_target_invalid";
    pub const UNSUPPORTED_MAP_ADJOINT: &str = "unsupported_map_adjoint";
    pub const INCREMENT_SOURCE_INVALID: &str = "increment_source_invalid";
    pub const INCREMENT_BINDING_INVALID: &str = "increment_binding_invalid";
    pub const UNSUPPORTED_INCREMENT_ADJOINT: &str = "unsupported_increment_adjoint";
    pub const MAP_SHAPE_MISMATCH: &str = "map_shape_mismatch";
    pub const UNSUPPORTED_SPLIT_EXPLICIT: &str = "unsupported_split_explicit";
    pub const SPLIT_EXPLICIT_INVALID: &str = "split_explicit_invalid";
    pub const UNSUPPORTED_CROSSING_UPDATE: &str = "unsupported_crossing_update";
    pub const UNSUPPORTED_DT_SCOPE: &str = "unsupported_dt_scope";
    pub const UNSUPPORTED_HELD_INPUTS: &str = "unsupported_held_inputs";
    pub const DT_SCOPE_NOT_LOCAL: &str = "dt_scope_not_local";
    pub const DT_SCOPE_BIND_DT: &str = "dt_scope_bind_dt";
    pub const RESHARD_WITHOUT_SHARD_SCOPE: &str = "reshard_without_shard_scope";
    pub const AXES_UNRESOLVED: &str = "axes_unresolved";
    pub const NAME_UNRESOLVED: &str = "name_unresolved";
    pub const NAME_WRONG_KIND: &str = "name_wrong_kind";
    pub const OPERATOR_UNDEFINED: &str = "operator_undefined";
    pub const TERM_SELECTED_TWICE: &str = "term_selected_twice";
    pub const SELECTOR_MATCHES_NOTHING: &str = "selector_matches_nothing";
    pub const AMBIGUOUS_TERM_OWNER: &str = "ambiguous_term_owner";
    pub const TERM_ORIGIN_UNKNOWN: &str = "term_origin_unknown";
    pub const INLINE_COMPONENT_UNRESOLVED: &str = "inline_component_unresolved";
    pub const INLINE_NOT_LINEAR: &str = "inline_not_linear";
    pub const OPERATOR_NOT_ADVANCED: &str = "operator_not_advanced";
    pub const OPERATOR_ADVANCED_TWICE: &str = "operator_advanced_twice";
    pub const IMEX_PARTITION_INVALID: &str = "imex_partition_invalid";
    pub const DUPLICATE_NODE_ID: &str = "duplicate_node_id";
    pub const NODE_ID_RESERVED: &str = "node_id_reserved";
    pub const HOLD_TENDENCY_CHILD_NOT_LEAF: &str = "hold_tendency_child_not_leaf";
    pub const TSTOP_OFF_FIXED_STEP: &str = "tstop_off_fixed_step";
    pub const PRECISION_CONTRADICTS_DECLARATION: &str = "precision_contradicts_declaration";
    pub const PRECISION_RHS_BELOW_STATE: &str = "precision_rhs_below_state";
    pub const PRECISION_CONFLICT: &str = "precision_conflict";
    pub const PRECISION_LOW_WITH_CLASSICAL_ROSENBROCK: &str =
        "precision_low_with_classical_rosenbrock";
    pub const WRT_MATCHES_NOTHING: &str = "wrt_matches_nothing";
    pub const WRT_BOUND_PARAMETER: &str = "wrt_bound_parameter";
    pub const STEP_CONTROL_MISSING: &str = "step_control_missing";
    pub const STEP_AFTER_INVALID: &str = "step_after_invalid";
    pub const FREEZE_INVALID: &str = "freeze_invalid";
    pub const LIMIT_EXPR_INVALID: &str = "limit_expr_invalid";
    pub const ADAPTIVE_WITHOUT_ERROR_ESTIMATE: &str = "adaptive_without_error_estimate";
    pub const TIME_INTERVAL_MISSING: &str = "time_interval_missing";
    pub const TIME_INTERVAL_EMPTY: &str = "time_interval_empty";
    pub const TIME_INVALID_DATE: &str = "time_invalid_date";
    pub const TIME_ORIGIN_INVALID: &str = "time_origin_invalid";
    pub const BIND_DT_LEAF_WITHOUT_DT0: &str = "bind_dt_leaf_without_dt0";
    pub const BIND_DT_CONFLICT: &str = "bind_dt_conflict";
    pub const UNSUPPORTED_OPERATOR_BIND_DT: &str = "unsupported_operator_bind_dt";
    pub const AUTO_STRATEGY_UNAVAILABLE: &str = "auto_strategy_unavailable";
    pub const BAND_MODEL_FAILED: &str = "band_model_failed";
    pub const RESERVED_COMPONENT_NAME: &str = "reserved_component_name";
    pub const PARTITION_AXIS_MISSING: &str = "partition_axis_missing";
    pub const PARTITION_TOO_FINE: &str = "partition_too_fine";
    pub const PARTITION_CONFLICT: &str = "partition_conflict";
    pub const VALIDATION_RHS_SUM_FAILED: &str = "validation_rhs_sum_failed";
    pub const VALIDATION_BAND_MODEL_FAILED: &str = "validation_band_model_failed";
    pub const VALIDATION_EMPTY_OPERATOR: &str = "validation_empty_operator";
    pub const AUTO_STIFFNESS_READS_FORCING: &str = "auto_stiffness_reads_forcing";
    pub const FORCING_WITHOUT_SCALE: &str = "forcing_without_scale";
    pub const FORCING_RECORDS_INVALID: &str = "forcing_records_invalid";
    pub const FORCING_REFRESH_NOT_HIT: &str = "forcing_refresh_not_hit";
    pub const SOLVE_BOUNDS_INVALID: &str = "solve_bounds_invalid";
    pub const SOLVE_BOUNDS_SIGN: &str = "solve_bounds_sign";
    pub const SOLVE_SCALE_INVALID: &str = "solve_scale_invalid";
    pub const SOLVE_CHORD_INVALID: &str = "solve_chord_invalid";
    pub const ABSTOL_INVALID: &str = "abstol_invalid";
    pub const SOLVE_RELAX_INVALID: &str = "solve_relax_invalid";
    pub const OPERATOR_MIXES_KINDS: &str = "operator_mixes_kinds";
    pub const OPERATOR_KIND_MISMATCH: &str = "operator_kind_mismatch";
    pub const ALGEBRAIC_UNKNOWN_UNSOLVED: &str = "algebraic_unknown_unsolved";
    pub const ALGEBRAIC_UNKNOWN_SOLVED_TWICE: &str = "algebraic_unknown_solved_twice";
    pub const SOLVE_NODES_INCONSISTENT: &str = "solve_nodes_inconsistent";
    pub const SOLVE_STRUCTURALLY_SINGULAR: &str = "solve_structurally_singular";
    pub const MAPPED_UNKNOWN_INVALID: &str = "mapped_unknown_invalid";
    pub const SEEDED_UNKNOWN_INVALID: &str = "seeded_unknown_invalid";
    pub const SOLVE_PAIRING_AMBIGUOUS: &str = "solve_pairing_ambiguous";
    pub const DAE_METHOD_INVALID: &str = "dae_method_invalid";
    pub const UNSUPPORTED_SOLVE_PAIRING: &str = "unsupported_solve_pairing";
    pub const UNSUPPORTED_DAE_BOUNDS: &str = "unsupported_dae_bounds";
    pub const UNSUPPORTED_DAE_INITIALIZE: &str = "unsupported_dae_initialize";
    pub const UNSUPPORTED_SOLVE_OPTION: &str = "unsupported_solve_option";
    pub const UNSUPPORTED_BOUND_REFERENCE: &str = "unsupported_bound_reference";
    pub const UNSUPPORTED_RELAX_ADJOINT: &str = "unsupported_relax_adjoint";
    pub const UNSUPPORTED_SUBCYCLE_ADJOINT: &str = "unsupported_subcycle_adjoint";
    pub const UNSUPPORTED_LIFT: &str = "unsupported_lift";
    pub const SUBCYCLE_GROUP_INVALID: &str = "subcycle_group_invalid";
    pub const SUBCYCLE_GROUP_COUPLED: &str = "subcycle_group_coupled";
    pub const SUBCYCLE_HOLD_INVALID: &str = "subcycle_hold_invalid";
    pub const SUBCYCLE_LOCATE_INVALID: &str = "subcycle_locate_invalid";

    /// Every code above, for the test that checks them against
    /// spec/planner-errors.json.
    pub const ALL: &[&str] = &[
        RUN_CONFIG_INVALID,
        VERSION_UNSUPPORTED,
        TOY_MODEL_NOT_PLANNABLE,
        MODEL_LOAD_FAILED,
        SOLVER_EXTERNAL_MISMATCH,
        MODEL_FLATTEN_FAILED,
        UNSUPPORTED_EVENT,
        UNSUPPORTED_PARAMETER_UPDATE,
        UNSUPPORTED_FORCING,
        UNSUPPORTED_FORCING_ADJOINT,
        UNSUPPORTED_INDEX_SET,
        UNSUPPORTED_INITIALIZATION,
        UNSUPPORTED_MAP_PARAMETER_TARGET,
        MAP_PARAMETER_TARGET_INVALID,
        UNSUPPORTED_MAP_ADJOINT,
        MAP_SHAPE_MISMATCH,
        INCREMENT_SOURCE_INVALID,
        INCREMENT_BINDING_INVALID,
        UNSUPPORTED_INCREMENT_ADJOINT,
        UNSUPPORTED_SPLIT_EXPLICIT,
        UNSUPPORTED_CROSSING_UPDATE,
        UNSUPPORTED_DT_SCOPE,
        UNSUPPORTED_HELD_INPUTS,
        DT_SCOPE_NOT_LOCAL,
        DT_SCOPE_BIND_DT,
        RESHARD_WITHOUT_SHARD_SCOPE,
        AXES_UNRESOLVED,
        NAME_UNRESOLVED,
        NAME_WRONG_KIND,
        OPERATOR_UNDEFINED,
        TERM_SELECTED_TWICE,
        SELECTOR_MATCHES_NOTHING,
        AMBIGUOUS_TERM_OWNER,
        TERM_ORIGIN_UNKNOWN,
        INLINE_COMPONENT_UNRESOLVED,
        INLINE_NOT_LINEAR,
        OPERATOR_NOT_ADVANCED,
        OPERATOR_ADVANCED_TWICE,
        IMEX_PARTITION_INVALID,
        DUPLICATE_NODE_ID,
        NODE_ID_RESERVED,
        HOLD_TENDENCY_CHILD_NOT_LEAF,
        TSTOP_OFF_FIXED_STEP,
        PRECISION_CONTRADICTS_DECLARATION,
        PRECISION_RHS_BELOW_STATE,
        PRECISION_CONFLICT,
        PRECISION_LOW_WITH_CLASSICAL_ROSENBROCK,
        WRT_MATCHES_NOTHING,
        WRT_BOUND_PARAMETER,
        STEP_CONTROL_MISSING,
        ADAPTIVE_WITHOUT_ERROR_ESTIMATE,
        TIME_INTERVAL_MISSING,
        TIME_INTERVAL_EMPTY,
        TIME_INVALID_DATE,
        TIME_ORIGIN_INVALID,
        BIND_DT_LEAF_WITHOUT_DT0,
        BIND_DT_CONFLICT,
        UNSUPPORTED_OPERATOR_BIND_DT,
        AUTO_STRATEGY_UNAVAILABLE,
        BAND_MODEL_FAILED,
        RESERVED_COMPONENT_NAME,
        PARTITION_AXIS_MISSING,
        PARTITION_TOO_FINE,
        PARTITION_CONFLICT,
        VALIDATION_RHS_SUM_FAILED,
        VALIDATION_BAND_MODEL_FAILED,
        VALIDATION_EMPTY_OPERATOR,
        AUTO_STIFFNESS_READS_FORCING,
        FORCING_WITHOUT_SCALE,
        FORCING_RECORDS_INVALID,
        FORCING_REFRESH_NOT_HIT,
        SOLVE_BOUNDS_INVALID,
        SOLVE_BOUNDS_SIGN,
        SOLVE_SCALE_INVALID,
        SOLVE_CHORD_INVALID,
        ABSTOL_INVALID,
        SOLVE_RELAX_INVALID,
        OPERATOR_MIXES_KINDS,
        OPERATOR_KIND_MISMATCH,
        ALGEBRAIC_UNKNOWN_UNSOLVED,
        ALGEBRAIC_UNKNOWN_SOLVED_TWICE,
        SOLVE_NODES_INCONSISTENT,
        SOLVE_STRUCTURALLY_SINGULAR,
        MAPPED_UNKNOWN_INVALID,
        SEEDED_UNKNOWN_INVALID,
        SOLVE_PAIRING_AMBIGUOUS,
        DAE_METHOD_INVALID,
        UNSUPPORTED_SOLVE_PAIRING,
        UNSUPPORTED_DAE_BOUNDS,
        UNSUPPORTED_DAE_INITIALIZE,
        UNSUPPORTED_SOLVE_OPTION,
        UNSUPPORTED_BOUND_REFERENCE,
        UNSUPPORTED_RELAX_ADJOINT,
        UNSUPPORTED_SUBCYCLE_ADJOINT,
        UNSUPPORTED_LIFT,
        SUBCYCLE_GROUP_INVALID,
        SUBCYCLE_GROUP_COUPLED,
        SUBCYCLE_HOLD_INVALID,
        SUBCYCLE_LOCATE_INVALID,
    ];
}

/// A refusal: a code of spec/planner-errors.json, the JSON pointer into the
/// run config it concerns (`/model` for the model), and a message. Only the
/// code and the pointer are conformance-tested (spec/plan.md §4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub code: &'static str,
    pub pointer: String,
    pub message: String,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at {:?}: {}", self.code, self.pointer, self.message)
    }
}

/// Why planning stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    /// A refusal of the spec (spec/planner-errors.json).
    Refused(Refusal),
    /// A step the planner cannot take: a band source that gives no bands, or a leaf resolved without the structure facts
    /// it needs. Never a refusal: it names what is missing.
    NotYetImplemented(String),
    /// A file could not be read or written.
    Io(String),
    /// EarthSciAST or EarthSciASTDiff failed on a document the planner built
    /// itself, or on a call the spec gives no refusal for: a bug in the
    /// planner or upstream, never a refusal.
    Internal(String),
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Refused(r) => write!(f, "refused: {r}"),
            PlanError::NotYetImplemented(s) => write!(f, "not yet implemented: {s}"),
            PlanError::Io(s) => write!(f, "{s}"),
            PlanError::Internal(s) => write!(f, "internal error: {s}"),
        }
    }
}

impl std::error::Error for PlanError {}

/// A refusal with `code` at `pointer`.
pub fn refuse(
    code: &'static str,
    pointer: impl Into<String>,
    message: impl Into<String>,
) -> PlanError {
    PlanError::Refused(Refusal {
        code,
        pointer: pointer.into(),
        message: message.into(),
    })
}

/// A JSON pointer token (RFC 6901): `~` as `~0`, `/` as `~1`.
pub fn token(s: &str) -> String {
    s.replace('~', "~0").replace('/', "~1")
}

/// `base` extended by one reference token.
pub fn ptr(base: &str, tok: impl std::fmt::Display) -> String {
    format!("{base}/{}", token(&tok.to_string()))
}

pub type Result<T> = std::result::Result<T, PlanError>;
