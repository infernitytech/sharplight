/* Prints the verbs ABI offsets and constants that src/Sharplight.Distributed/Transport/Rdma/Verbs/VerbsNative.cs and
 * VerbsQueuePair.cs hard-code (issue #58). Compare after an rdma-core upgrade:
 *   gcc -I<rdma-core>/usr/include tools/rdma-layout-check.c -o /tmp/rdma-layout && /tmp/rdma-layout
 * (headers: libibverbs-dev, or `apt-get download libibverbs-dev && dpkg-deb -x` without root).
 * Checked against rdma-core 50 (Ubuntu 24.04). */
#include <stdio.h>
#include <stddef.h>
#include <infiniband/verbs.h>
#define O(t,f) printf("%-40s %zu\n", #t "." #f, offsetof(struct t, f))
#define S(t) printf("%-40s %zu\n", "sizeof " #t, sizeof(struct t))
int main(){
 O(ibv_context,device); O(ibv_context,ops.poll_cq); O(ibv_context,ops.req_notify_cq); O(ibv_context,ops.post_send); O(ibv_context,ops.post_recv);
 O(ibv_cq,context); O(ibv_qp,context); O(ibv_qp,qp_num); O(ibv_mr,lkey); O(ibv_mr,rkey); O(ibv_mr,addr);
 O(ibv_comp_channel,fd);
 S(ibv_qp_init_attr); O(ibv_qp_init_attr,send_cq); O(ibv_qp_init_attr,recv_cq); O(ibv_qp_init_attr,srq); O(ibv_qp_init_attr,cap); O(ibv_qp_init_attr,cap.max_send_wr); O(ibv_qp_init_attr,cap.max_recv_wr);O(ibv_qp_init_attr,cap.max_send_sge);O(ibv_qp_init_attr,cap.max_recv_sge);O(ibv_qp_init_attr,cap.max_inline_data); O(ibv_qp_init_attr,qp_type); O(ibv_qp_init_attr,sq_sig_all);
 S(ibv_qp_attr); O(ibv_qp_attr,qp_state); O(ibv_qp_attr,path_mtu); O(ibv_qp_attr,rq_psn); O(ibv_qp_attr,sq_psn); O(ibv_qp_attr,dest_qp_num); O(ibv_qp_attr,qp_access_flags);
 O(ibv_qp_attr,ah_attr); O(ibv_qp_attr,ah_attr.grh.dgid); O(ibv_qp_attr,ah_attr.grh.flow_label); O(ibv_qp_attr,ah_attr.grh.sgid_index); O(ibv_qp_attr,ah_attr.grh.hop_limit); O(ibv_qp_attr,ah_attr.grh.traffic_class);
 O(ibv_qp_attr,ah_attr.dlid); O(ibv_qp_attr,ah_attr.sl); O(ibv_qp_attr,ah_attr.src_path_bits); O(ibv_qp_attr,ah_attr.static_rate); O(ibv_qp_attr,ah_attr.is_global); O(ibv_qp_attr,ah_attr.port_num);
 O(ibv_qp_attr,pkey_index); O(ibv_qp_attr,max_rd_atomic); O(ibv_qp_attr,max_dest_rd_atomic); O(ibv_qp_attr,min_rnr_timer); O(ibv_qp_attr,port_num); O(ibv_qp_attr,timeout); O(ibv_qp_attr,retry_cnt); O(ibv_qp_attr,rnr_retry);
 S(ibv_port_attr); O(ibv_port_attr,state); O(ibv_port_attr,max_mtu); O(ibv_port_attr,active_mtu); O(ibv_port_attr,lid); O(ibv_port_attr,link_layer);
 S(ibv_wc); O(ibv_wc,wr_id); O(ibv_wc,status); O(ibv_wc,opcode); O(ibv_wc,vendor_err); O(ibv_wc,byte_len);
 S(ibv_sge); S(ibv_send_wr); O(ibv_send_wr,wr_id); O(ibv_send_wr,next); O(ibv_send_wr,sg_list); O(ibv_send_wr,num_sge); O(ibv_send_wr,opcode); O(ibv_send_wr,send_flags);
 S(ibv_recv_wr); O(ibv_recv_wr,wr_id); O(ibv_recv_wr,next); O(ibv_recv_wr,sg_list); O(ibv_recv_wr,num_sge);
 printf("IBV_QP_STATE %d AV %d PATH_MTU %d PKEY %d PORT %d ACCESS %d DEST_QPN %d RQ_PSN %d MAX_DEST_RD %d MIN_RNR %d TIMEOUT %d RETRY %d RNR_RETRY %d SQ_PSN %d MAX_QP_RD %d\n",
 IBV_QP_STATE,IBV_QP_AV,IBV_QP_PATH_MTU,IBV_QP_PKEY_INDEX,IBV_QP_PORT,IBV_QP_ACCESS_FLAGS,IBV_QP_DEST_QPN,IBV_QP_RQ_PSN,IBV_QP_MAX_DEST_RD_ATOMIC,IBV_QP_MIN_RNR_TIMER,IBV_QP_TIMEOUT,IBV_QP_RETRY_CNT,IBV_QP_RNR_RETRY,IBV_QP_SQ_PSN,IBV_QP_MAX_QP_RD_ATOMIC);
 printf("INIT %d RTR %d RTS %d ERR %d RC %d ACTIVE %d ETH %d IB %d SEND %d SIGNALED %d INLINE %d LOCAL_WRITE %d\n", IBV_QPS_INIT, IBV_QPS_RTR, IBV_QPS_RTS, IBV_QPS_ERR, IBV_QPT_RC, IBV_PORT_ACTIVE, IBV_LINK_LAYER_ETHERNET, IBV_LINK_LAYER_INFINIBAND, IBV_WR_SEND, IBV_SEND_SIGNALED, IBV_SEND_INLINE, IBV_ACCESS_LOCAL_WRITE);
}
