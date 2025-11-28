"""
Analizador de Intención - Detecta la intención del usuario
Analiza el mensaje para determinar el tipo de búsqueda y filtros a aplicar
"""

from typing import Dict, Optional


class AnalizadorIntencion:
    """Analizador de intención de mensajes de usuario"""
    
    # Palabras clave para detección de intenciones
    SALUDOS = [
        "hola", "buenos días", "buenas tardes", "buenas noches", 
        "hey", "hi", "qué tal", "como estas"
    ]
    
    ORIENTACION_KEYWORDS = [
        "no sé qué", "no se que", "orientación", "orientacion", "vocacional",
        "qué trabajo me conviene", "que trabajo me conviene", "ayúdame a elegir",
        "ayudame a elegir", "no sé qué buscar", "no se que buscar", "qué me recomiendas",
        "que me recomiendas", "según mis", "segun mis", "para mi perfil",
        "qué carrera", "que carrera", "en qué puedo trabajar", "en que puedo trabajar",
        "me gustaría saber", "me gustaria saber", "consejo", "sugerencia",
        "no tengo experiencia en nada", "primer trabajo", "empezar a trabajar"
    ]
    
    PERFILES_KEYWORDS = {
        "comunicativo": ["hablar", "comunicar", "personas", "gente", "social", "atender", "conversar"],
        "analitico": ["números", "numeros", "analizar", "datos", "calcular", "matemáticas", "matematicas", "excel"],
        "creativo": ["crear", "diseñar", "diseñ", "arte", "creativo", "innovar", "ideas"],
        "tecnico": ["arreglar", "reparar", "máquinas", "maquinas", "técnico", "tecnico", "construir", "manual"],
        "servicio": ["ayudar", "cuidar", "servir", "apoyar", "asistir", "colaborar"],
        "tecnologico": ["computadora", "sistemas", "programar", "tecnología", "tecnologia", "software", "internet"]
    }
    
    # Mapeo de perfiles a sectores de búsqueda
    PERFILES_A_SECTORES = {
        "comunicativo": "ventas atención cliente marketing recursos humanos",
        "analitico": "contabilidad finanzas administración análisis",
        "creativo": "diseño marketing publicidad community manager",
        "tecnico": "producción mantenimiento operaciones técnico",
        "servicio": "enfermería asistente limpieza seguridad atención",
        "tecnologico": "sistemas soporte técnico programación tecnología"
    }
    
    SIN_EXPERIENCIA_KEYWORDS = [
        "sin experiencia", "no experiencia", "primer empleo", 
        "recién egresado", "practicante", "practicas"
    ]
    
    DISCAPACIDAD_KEYWORDS = [
        "discapacidad", "discapacitado", "pcd", "inclusivo", "inclusión"
    ]
    
    # Mapeo de ciudades a departamentos
    DEPARTAMENTOS = {
        "lima": "LIMA",
        "arequipa": "AREQUIPA",
        "cusco": "CUSCO",
        "piura": "PIURA",
        "la libertad": "LA LIBERTAD",
        "trujillo": "LA LIBERTAD",
        "lambayeque": "LAMBAYEQUE",
        "chiclayo": "LAMBAYEQUE",
        "junín": "JUNIN",
        "huancayo": "JUNIN",
        "callao": "CALLAO",
        "ica": "ICA",
        "ancash": "ANCASH",
        "loreto": "LORETO",
        "iquitos": "LORETO",
        "cajamarca": "CAJAMARCA",
        "puno": "PUNO",
        "tacna": "TACNA",
        "ayacucho": "AYACUCHO",
        "huánuco": "HUANUCO",
        "san martín": "SAN MARTIN",
        "ucayali": "UCAYALI",
        "apurímac": "APURIMAC",
        "amazonas": "AMAZONAS",
        "madre de dios": "MADRE DE DIOS",
        "moquegua": "MOQUEGUA",
        "tumbes": "TUMBES",
        "pasco": "PASCO",
        "huancavelica": "HUANCAVELICA",
        "sullana": "PIURA"
    }
    
    def detectar_intencion(self, mensaje: str) -> Dict:
        """
        Detecta la intención del mensaje para mejorar la búsqueda
        
        Args:
            mensaje: Texto del mensaje del usuario
            
        Returns:
            Diccionario con las intenciones detectadas
        """
        mensaje_lower = mensaje.lower()
        
        intencion = {
            "es_saludo": False,
            "busca_sin_experiencia": False,
            "busca_discapacidad": False,
            "busca_orientacion": False,
            "departamento": None,
            "perfil_sugerido": None
        }
        
        # Detectar saludos
        if any(saludo in mensaje_lower for saludo in self.SALUDOS):
            intencion["es_saludo"] = True
        
        # Detectar búsqueda de orientación vocacional
        if any(keyword in mensaje_lower for keyword in self.ORIENTACION_KEYWORDS):
            intencion["busca_orientacion"] = True
        
        # Detectar perfil según palabras clave
        for perfil, keywords in self.PERFILES_KEYWORDS.items():
            if any(keyword in mensaje_lower for keyword in keywords):
                intencion["perfil_sugerido"] = perfil
                break
        
        # Detectar búsqueda sin experiencia
        if any(term in mensaje_lower for term in self.SIN_EXPERIENCIA_KEYWORDS):
            intencion["busca_sin_experiencia"] = True
        
        # Detectar búsqueda para discapacidad
        if any(term in mensaje_lower for term in self.DISCAPACIDAD_KEYWORDS):
            intencion["busca_discapacidad"] = True
        
        # Detectar departamentos
        for ciudad, depto in self.DEPARTAMENTOS.items():
            if ciudad in mensaje_lower:
                intencion["departamento"] = depto
                break
        
        return intencion
    
    def obtener_consulta_busqueda(self, mensaje: str, intencion: Dict) -> str:
        """
        Obtiene la consulta de búsqueda optimizada según la intención
        
        Args:
            mensaje: Mensaje original del usuario
            intencion: Diccionario de intención detectada
            
        Returns:
            Consulta optimizada para búsqueda
        """
        # Si detectamos un perfil, enriquecer la búsqueda
        if intencion.get("perfil_sugerido"):
            return self.PERFILES_A_SECTORES.get(intencion["perfil_sugerido"], mensaje)
        
        return mensaje
    
    def construir_filtros(self, intencion: Dict) -> Optional[Dict]:
        """
        Construye los filtros de Pinecone basados en la intención
        
        Args:
            intencion: Diccionario de intención detectada
            
        Returns:
            Filtros para Pinecone o None si no hay filtros
        """
        if not (intencion.get("busca_sin_experiencia") or 
                intencion.get("busca_discapacidad") or 
                intencion.get("departamento")):
            return None
        
        condiciones = []
        
        if intencion.get("busca_sin_experiencia"):
            condiciones.append({"sin_experiencia": {"$eq": True}})
        
        if intencion.get("busca_discapacidad"):
            condiciones.append({"espcd": {"$eq": True}})
        
        if intencion.get("departamento"):
            condiciones.append({"departamento": {"$eq": intencion["departamento"]}})
        
        # Solo agregar filtro de activo
        condiciones.append({"activo": {"$eq": True}})
        
        if len(condiciones) > 1:
            return {"$and": condiciones}
        elif len(condiciones) == 1:
            return condiciones[0]
        
        return None


# Instancia singleton del Analizador de Intención
analizador_intencion = AnalizadorIntencion()
