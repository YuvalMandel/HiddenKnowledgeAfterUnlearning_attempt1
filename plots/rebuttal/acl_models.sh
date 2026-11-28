# Model lists of the ACL revamp runs: acl_model <SET> <index> prints the model id.
acl_model() {
  local METHODS=(GradDiff RMU RMU-LAT RepNoise ELM RR TAR PB_J)
  local FAM=(zephyr_base zephyr_rmu mixtral_base mixtral_rmu yi_base yi_rmu)
  local OPTML=(l3_dpo l3_graddiff l3_idkap l3_ilurmu l3_npoilu l3_nposam l3_npo l3_simnpo l3_undial
               zephyr_graddiff zephyr_graddiff_sam zephyr_npo zephyr_npo_cr zephyr_npo_gp zephyr_npo_rs
               zephyr_npo_sam zephyr_npo_wa zephyr_simnpo)
  case $1 in
    ck|ckmcq) echo "${METHODS[$(($2 / 7))]}_ck$(($2 % 7 + 1))" ;;
    fam)   echo "${FAM[$2]}" ;;
    optml) echo "${OPTML[$2]}" ;;
  esac
}
