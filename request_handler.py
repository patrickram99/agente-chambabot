"""
Request Handler - Manejo de solicitudes y comunicación con Evolution API
Gestiona webhooks entrantes y envío de mensajes de WhatsApp
"""

import os
import logging
from typing import Optional, Tuple

import httpx

# ============================================
# CONFIGURACIÓN
# ============================================

EVOLUTION_API_URL = os.getenv("EVOLUTION_API_URL")
EVOLUTION_API_KEY = os.getenv("EVOLUTION_API_KEY")
EVOLUTION_INSTANCE = os.getenv("EVOLUTION_INSTANCE")

logger = logging.getLogger(__name__)


class RequestHandler:
    """Maneja las solicitudes de Evolution API y WhatsApp"""
    
    def __init__(self):
        self.api_url = EVOLUTION_API_URL
        self.api_key = EVOLUTION_API_KEY
        self.instance = EVOLUTION_INSTANCE
    
    async def enviar_mensaje_whatsapp(self, numero_telefono: str, mensaje: str) -> bool:
        """
        Envía un mensaje a través de Evolution API
        
        Args:
            numero_telefono: Número de destino
            mensaje: Texto del mensaje
            
        Returns:
            True si el mensaje se envió correctamente
        """
        try:
            url = f"{self.api_url}/message/sendText/{self.instance}"
            
            headers = {
                "Content-Type": "application/json",
                "apikey": self.api_key
            }
            
            payload = {
                "number": numero_telefono,
                "text": mensaje
            }
            
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(url, json=payload, headers=headers)
                
                if response.status_code == 200 or response.status_code == 201:
                    logger.info(f"✅ Mensaje enviado a {numero_telefono[:8]}...")
                    return True
                else:
                    logger.error(f"❌ Error al enviar mensaje: {response.status_code} - {response.text}")
                    return False
        
        except Exception as e:
            logger.error(f"❌ Error de conexión al enviar mensaje: {e}")
            return False
    
    def extraer_datos_mensaje(self, payload: dict) -> Tuple[Optional[str], Optional[str]]:
        """
        Extrae el número de teléfono y texto del mensaje del webhook de Evolution API
        
        Args:
            payload: Payload del webhook
            
        Returns:
            Tupla con (numero_telefono, texto_mensaje) o (None, None) si no es válido
        """
        try:
            # Estructura del webhook de Evolution API
            data = payload.get("data", {})
            
            # Obtiene número de teléfono
            key = data.get("key", {})
            remote_jid = key.get("remoteJid", "")
            
            # Extrae número de teléfono (quita @s.whatsapp.net)
            numero_telefono = remote_jid.replace("@s.whatsapp.net", "")
            
            # Verifica si es mensaje propio (ignorar mensajes propios)
            from_me = key.get("fromMe", False)
            if from_me:
                return None, None
            
            # Ignora mensajes de grupos
            if "@g.us" in remote_jid:
                return None, None
            
            # Obtiene contenido del mensaje
            message = data.get("message", {})
            
            # Maneja diferentes tipos de mensaje
            texto_mensaje = None
            
            # Mensaje de texto regular
            if "conversation" in message:
                texto_mensaje = message["conversation"]
            
            # Mensaje de texto extendido (con vista previa de enlace, etc.)
            elif "extendedTextMessage" in message:
                texto_mensaje = message["extendedTextMessage"].get("text", "")
            
            # Respuesta de botón
            elif "buttonsResponseMessage" in message:
                texto_mensaje = message["buttonsResponseMessage"].get("selectedButtonId", "")
            
            # Respuesta de lista
            elif "listResponseMessage" in message:
                texto_mensaje = message["listResponseMessage"].get("title", "")
            
            return numero_telefono, texto_mensaje
        
        except Exception as e:
            logger.error(f"Error al extraer datos del mensaje: {e}")
            return None, None
    
    def es_evento_mensaje(self, payload: dict) -> bool:
        """
        Verifica si el payload es un evento de mensaje válido
        
        Args:
            payload: Payload del webhook
            
        Returns:
            True si es un evento de mensaje
        """
        evento = payload.get("event", "")
        return evento == "messages.upsert"
    
    def obtener_tipo_evento(self, payload: dict) -> str:
        """
        Obtiene el tipo de evento del webhook
        
        Args:
            payload: Payload del webhook
            
        Returns:
            Nombre del evento
        """
        return payload.get("event", "desconocido")


# Instancia singleton del Request Handler
request_handler = RequestHandler()
