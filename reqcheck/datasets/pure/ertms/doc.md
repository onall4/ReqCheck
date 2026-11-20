# ERTMS/ETCS Functional Requirements Specification（节选）

来源：PURE 数据集 `2007-ertms.xml`（Ferrari, Spagnolo, Gnesi, 2017，CC BY 4.0）。条目为原文句子逐字照录，
只去掉了 PURE 用来标记“必选项”的前缀 M。

## 4.1.3 Shunting operation

- E1：Transfer to Shunting on driver’s selection shall only be possible when stationary.
- E2：Exit from Shunting shall only be possible when the train is stationary.
- E3：Exit from Shunting shall take place when the driver selects exit from shunting.

## 4.3.7 Supervision of movement authorities and speed limits

- E4：The driver shall be able to release an ETCS emergency brake application when stationary.

## 4.6.4 Emergency stop to train(s)

- E5：When a train has received an emergency stop ETCS shall command the emergency brake.
- E6：If the train has already passed the location for the emergency stop the command shall be ignored.

## 4.6.12 Train trip

- E7：When a traction unit passes a stop-signal the emergency brake shall be triggered.
- E8：The emergency brake shall be applied until the traction unit is stationary.

## 4.5.2 Passing a stop signal with restricted movement authority

- E9：When the train passes the stop signal, the train trip function shall be suppressed.
- E10：The driver shall select an override control according to the permission received.

## 4.1.6 Isolation

- E11：When the ETCS trainborne equipment is isolated, the system shall not show any ETCS information other than the fact that the system is isolated.

## 4.6.4 Emergency stop indication

- E12：The emergency stop shall be indicated to the driver on the DMI.
