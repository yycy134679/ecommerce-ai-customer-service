-- MySQL dump 10.13  Distrib 8.4.11, for Linux (aarch64)
--
-- Host: localhost    Database: mewhelp
-- ------------------------------------------------------
-- Server version	8.4.11

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!50503 SET NAMES utf8mb4 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_UNIQUE_CHECKS=@@UNIQUE_CHECKS, UNIQUE_CHECKS=0 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;

--
-- Table structure for table `faq`
--

DROP TABLE IF EXISTS `faq`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `faq` (
  `id` int NOT NULL AUTO_INCREMENT,
  `question` varchar(255) COLLATE utf8mb4_unicode_ci NOT NULL,
  `answer` text COLLATE utf8mb4_unicode_ci NOT NULL,
  `category` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB AUTO_INCREMENT=13 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `faq`
--

LOCK TABLES `faq` WRITE;
/*!40000 ALTER TABLE `faq` DISABLE KEYS */;
INSERT INTO `faq` VALUES (1,'退货政策是什么？','签收后 7 天内，商品不影响二次销售即可申请退货。贴身衣物、定制商品和已拆封的食品不支持无理由退货。','退货'),(2,'怎么申请换货？','签收后 7 天内在订单页选择换货，填写要更换的规格并寄回商品。仓库验收后 1 个工作日内发出新商品。','换货'),(3,'退款多久到账？','仓库收到退货并验收通过后，退款原路退回，通常 1 到 3 个工作日到账，具体以支付渠道为准。','退款'),(4,'运费怎么计算？','单笔订单满 99 元包邮，未满 99 元收取 8 元运费。偏远地区运费以结算页显示为准。','运费'),(5,'退货运费谁承担？','商品质量问题由商家承担运费；非质量问题的无理由退货，寄回运费由顾客承担。','运费'),(6,'可以开发票吗？','支持开具电子普通发票。下单时填写抬头和税号，订单完成后 24 小时内发送到预留邮箱。','发票'),(7,'发票怎么开？','在订单详情页点击申请发票，填写抬头、税号和邮箱。已开票的订单不支持修改抬头，请核对后再提交。','发票'),(8,'快递显示签收但没收到怎么办？','先联系快递员确认投放位置，并查看门卫或驿站。仍未找到时回复“转人工”，我们会向承运商发起查件。','签收异常'),(9,'商品有质量问题怎么处理？','拍摄商品问题和外包装照片，在订单页提交售后申请。核实后可选择换货、退货退款或补发配件。','售后'),(10,'支持七天无理由退货吗？','大部分商品支持签收后 7 天内无理由退货，商品需保持完好、吊牌齐全。定制类和贴身类商品除外。','退货'),(11,'订单可以修改收货地址吗？','未发货的订单可以联系客服修改地址；已发货的订单需要联系承运商改派，可能产生额外费用。','订单'),(12,'怎么联系人工客服？','在对话中回复“转人工”，系统会创建工单并安排人工客服跟进。','售后');
/*!40000 ALTER TABLE `faq` ENABLE KEYS */;
UNLOCK TABLES;
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2026-10-21  7:50:01
