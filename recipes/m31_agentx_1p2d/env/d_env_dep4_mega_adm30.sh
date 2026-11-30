# MengqingCao/ATOM#118 extra hour: d_env_dep4_mega.sh with the decode's pd_admission max_pending_kv_fraction at 0.3
# (d_env.sh's default 0.15). Under DEP each DP rank is its own engine, so its byte budget is about 1/4 of a TP4 engine's.
D_PD_ADMISSION='{"enabled":true,"max_pending_kv_fraction":0.3,"num_reserved_decode_tokens":512}'
source "$(dirname "${BASH_SOURCE[0]}")/d_env_dep4_mega.sh"
